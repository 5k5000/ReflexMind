# ReflexMind

ReflexMind runs a Primary Generator (PG) and concurrent Urgency Evaluators (UEs)
on one model. When an occurrence arrives, its UE encodes the event prompt and
reads the live PG KV from vLLM's page table. The PG and each UE have separate
write targets. FlashInfer combines attention over the shared PG prefix and the
UE's private history, with rotary positions adjusted as the PG grows.

The runtime accepts text conversations and text events for these checkpoint
families.

- [Qwen3-VL-8B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking)
- [InternVL3.5-14B](https://huggingface.co/OpenGVLab/InternVL3_5-14B)
- [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it)

## Install

Use Linux, Python 3.11 or later, and one BF16-capable NVIDIA GPU with enough
memory for the selected checkpoint and KV cache. Use the CUDA runtime supported
by the [vLLM 0.32.0 wheel](https://pypi.org/project/vllm/0.32.0/) for your platform.
Install a matching CUDA toolkit with `nvcc` and put `ninja` on your PATH for
FlashInfer kernel compilation.
Have the checkpoint available locally. InternVL loads the modeling code bundled
with its checkpoint, so use a checkpoint directory you trust.

```sh
python -m pip install .
```

## Run a Qwen3-VL PREEMPT example

Set `MODEL_PATH` to your local `Qwen3-VL-8B-Thinking` checkpoint directory.
The event arrives after the PG generates eight tokens.

```sh
MODEL_PATH=/path/to/Qwen3-VL-8B-Thinking
CUDA_VISIBLE_DEVICES=0 python -m reflexmind "$MODEL_PATH" \
  --prompt "Suggest a few activities for an outdoor team afternoon." \
  --event "The venue just closed all outdoor areas because of lightning." \
  --event-at-token 8 \
  --max-steps 2300
```

Check for `event 0: PREEMPT` on stderr. The PG's continuation on stdout
should cancel the outdoor activities and suggest an indoor alternative or
rescheduling.

To rebuild the PG cache at each intervention, add
`--injection-mode full_writer_prefill`. This prefills the complete PG token
history and the new intervention, then continues from the prefill logits.

## Use a live session

The same Qwen3-VL example can also be run through the Python API.

```python
from reflexmind import ReflexMind

prompt = "Suggest a few activities for an outdoor team afternoon."
event = "The venue just closed all outdoor areas because of lightning."
max_steps = 2300

with ReflexMind("/path/to/Qwen3-VL-8B-Thinking") as model, model.session() as session:
    session.start([{"role": "user", "content": prompt}])
    event_id = None
    for _ in range(max_steps - 1):
        if event_id is None and (
            len(session.writer_token_ids) >= 8 or not session.has_work
        ):
            event_id = session.submit_event(event)
        if not session.has_work:
            break
        step = session.step()
        for index, action in step.decisions:
            print(f"event {index}: {action}")
    print(session.writer_text)
```

Call `start()`, `step()` and `close()` on the same consumer thread.
`submit_event()` may also be called by a producer thread. Events are admitted
at scheduling boundaries. Each UE begins with its event prompt and keeps its
private KV until it reaches a decision or its token limit.

The Python API selects this mode with
`model.session(injection_mode="full_writer_prefill")`. Sessions use
`incremental` by default.

`PREEMPT` and `VERIFY` enqueue guidance for the next PG forward.
`ACKNOWLEDGE` waits for the PG's natural EOS. `IGNORE` leaves the PG
stream alone. An event that ends without a valid decision returns
`UNRESOLVED`. `Step.decisions` reports completed events as `(event_id, action)`
pairs, and `Step.injected` identifies the events whose guidance was applied.
The default event budget is 256 tokens. Adjust it with
`model.session(max_event_tokens=...)` or `--max-event-tokens`. Qwen event
prompts end with an empty thinking block so the UE can generate its
decision JSON directly. Gemma reads the decision at EOS or at the end of this
budget.

Each process hosts one engine and each engine runs one PG session at a time.
The default logical context is 4,096 tokens. Set `max_model_len` when constructing
`ReflexMind` to adjust it. An event that runs out of context returns `UNRESOLVED`.
If the PG runs out of context for generation or an intervention, the session
raises a context-limit error. To resize the KV pool, set
`kv_cache_memory_bytes` when constructing `ReflexMind`.
`ACKNOWLEDGE` updates are applied only after a generated EOS token.
