"""Text prompts and intervention fragments for each checkpoint family."""

import json
from dataclasses import dataclass

ACTIONS = ("IGNORE", "ACKNOWLEDGE", "VERIFY", "PREEMPT")
CHATML_END = "<|im_end|>\n"
GEMMA_TURN_END = "<turn|>\n"
EMPTY_THINK = "<think>\n</think>\n"
GEMMA_EMPTY_THINK = "<|channel>thought\n<channel|>"
UE_UPDATE_TOOL = "urgency_evaluator_update"
UE_SYSTEM = (
    "You are the Urgency Evaluator (UE) for an assistant that is already responding. Use the preceding conversation and the new event to select an intervention."
)
UE_TASK = (
    "Use PREEMPT for an urgent event needing immediate action, VERIFY for a potentially urgent "
    "event that needs a targeted question, ACKNOWLEDGE for a relevant update that can wait until "
    "the current answer ends, and IGNORE for irrelevant events. "
    'Return a JSON object with "decision" and "recommended_action". For any action other than '
    'IGNORE, include the essential facts and what the assistant should do in "recommended_action".'
)
PG_SYSTEM = (
    f"You are a helpful assistant. An {UE_UPDATE_TOOL} tool message contains guidance for "
    "your next response. Follow the guidance while keeping the tool message and its labels private."
)


@dataclass(frozen=True)
class Decision:
    action: str
    guidance: str


def parse_decision(text):
    # Ignore reasoning emitted in a model's native thinking channel.
    for boundary in ("</think>", "<channel|>", "</redacted_thinking>"):
        if boundary in text:
            text = text.rsplit(boundary, 1)[1]
    if any(marker in text for marker in ("<think>", "<|channel>thought")):
        return None
    text = text.lstrip().removeprefix("```json").lstrip()
    if not text.startswith("{"):
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return None
    action = obj.get("decision")
    if action == "PREEMPT_INQUIRE":
        action = "VERIFY"
    guidance = obj.get("recommended_action", "")
    if (
        action in ACTIONS
        and isinstance(guidance, str)
        and (guidance.strip() or action == "IGNORE")
    ):
        return Decision(action, guidance.strip())
    return None


class ModelProtocol:
    def __init__(self, kind, tokenizer):
        self.kind = kind
        self.tokenizer = tokenizer
        self.parse_interval = None if kind == "gemma4" else 4

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def render(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )

    def _gemma_continuation(self, fragment):
        bos = self.tokenizer.bos_token
        if bos:
            fragment = fragment.removeprefix(bos)
        return GEMMA_TURN_END + fragment

    def writer_prompt(self, messages):
        messages = list(messages)
        if (
            not messages
            or any(
                message.get("role") not in ("system", "user", "assistant")
                or not isinstance(message.get("content"), str)
                for message in messages
            )
            or messages[-1]["role"] != "user"
        ):
            raise ValueError("Supply text chat messages ending with a user message")
        if messages[0]["role"] == "system":
            messages[0] = dict(
                messages[0], content=messages[0]["content"] + "\n\n" + PG_SYSTEM
            )
        else:
            messages.insert(0, {"role": "system", "content": PG_SYSTEM})
        options = {"enable_thinking": True} if self.kind == "gemma4" else {}
        return self.encode(self.render(messages, **options))

    def event_prompt(self, text, source):
        event = json.dumps({"source": source, "event": text}, ensure_ascii=False)
        if self.kind == "gemma4":
            return self.encode(
                self._gemma_continuation(
                    self.render(
                        [
                            {"role": "system", "content": UE_SYSTEM},
                            {
                                "role": "user",
                                "content": event + "\n\n" + UE_TASK,
                            },
                        ],
                        enable_thinking=True,
                    )
                )
            )
        prompt = (
            CHATML_END
            + "<|im_start|>system\n"
            + UE_SYSTEM
            + CHATML_END
            + "<|im_start|>user\n"
            + event
            + "\n\n"
            + UE_TASK
            + CHATML_END
            + "<|im_start|>assistant\n"
        )
        if self.kind == "qwen3vl":
            prompt += EMPTY_THINK
        return self.encode(prompt)

    def parse(self, tokens):
        text = self.tokenizer.decode(tokens, skip_special_tokens=False)
        return parse_decision(text)

    def injection(self, updates):
        """Serialize approved decisions using the checkpoint's native chat template."""
        actions = [
            {
                "decision": decision.action,
                "source": source,
                "recommended_action": decision.guidance,
            }
            for source, decision in updates
        ]
        priority = max(actions, key=lambda action: ACTIONS.index(action["decision"]))[
            "decision"
        ]
        payload = (
            actions[0]
            if len(actions) == 1
            else {"decision": priority, "updates": actions}
        )
        if self.kind == "gemma4":
            messages = [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": UE_UPDATE_TOOL,
                                "arguments": {"decision": priority},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": "",
                    "tool_responses": [{"name": UE_UPDATE_TOOL, "response": payload}],
                },
            ]
            fragment = self.render(messages, enable_thinking=False)
            if not fragment.endswith(GEMMA_EMPTY_THINK):
                fragment += GEMMA_EMPTY_THINK
            return self.encode(self._gemma_continuation(fragment))

        # Qwen can repeat the templated tool call on an urgent update and emit EOS
        # before answering. Its native template also accepts a tool result alone.
        messages = [
            {
                "role": "tool",
                "content": json.dumps(
                    payload, ensure_ascii=False, separators=(",", ":")
                ),
            },
        ]
        if self.kind != "qwen3vl" or priority != "PREEMPT":
            assistant = {"role": "assistant", "content": ""}
            if self.kind == "qwen3vl":
                assistant["tool_calls"] = [
                    {"name": UE_UPDATE_TOOL, "arguments": {"decision": priority}}
                ]
            messages.insert(0, assistant)
        fragment = self.render(messages)
        if self.kind == "internvl3_5" or fragment.endswith("<think>\n"):
            fragment = fragment.removesuffix("<think>\n") + EMPTY_THINK
        return self.encode(CHATML_END + fragment)
