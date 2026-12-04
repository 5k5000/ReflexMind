"""Event admission and decision-gated intervention at forward boundaries."""

from collections import deque
from dataclasses import dataclass, field
from threading import Lock


@dataclass(frozen=True)
class Step:
    writer_token_ids: tuple[int, ...] = ()
    decisions: tuple[tuple[int, str], ...] = ()
    injected: tuple[int, ...] = ()


@dataclass
class _Event:
    index: int
    text: str
    source: str
    tokens: list[int] = field(default_factory=list)
    request_id: str | None = None

    @property
    def role(self):
        return f"event-{self.index}"


INJECTION_MODES = ("incremental", "full_writer_prefill")


class Session:
    """One PG and a queue of text events for UEs."""

    def __init__(self, runtime, max_event_tokens, *, injection_mode="incremental"):
        if max_event_tokens < 1:
            raise ValueError("max_event_tokens must be positive")
        if injection_mode not in INJECTION_MODES:
            raise ValueError(f"Unknown injection mode: {injection_mode}")
        self._runtime = runtime
        self._protocol = runtime.protocol
        self._max_event_tokens = max_event_tokens
        self._injection_mode = injection_mode
        self._queue = deque()
        self._queue_lock = Lock()
        self._active = {}
        self._ready = []
        self._acknowledge = []
        self._next_index = 0
        self._writer = None
        self._writer_tokens = []
        self._writer_done = False
        self._closed = False

    def start(self, messages):
        if self._writer is not None or self._closed:
            raise RuntimeError("Start an unused session")
        try:
            prompt = self._protocol.writer_prompt(messages)
            budget = self._runtime.max_model_len - len(prompt) - 1
            if not prompt or budget < 1:
                raise ValueError("The PG prompt exceeds the context budget")
            self._writer = self._runtime._add("writer", prompt, budget)
            return self._consume(self._runtime._advance())
        except BaseException:
            self.close()
            raise

    def submit_event(self, text, *, source="notification"):
        """Queue a text event from the consumer or a producer thread."""
        if not isinstance(text, str) or not text.strip() or not isinstance(source, str):
            raise ValueError("Supply a nonempty event and a source string")
        with self._queue_lock:
            if self._writer is None or self._closed:
                raise RuntimeError("Start an open session before submitting events")
            if len(self._queue) >= 128:
                raise RuntimeError("The event queue is full")
            index = self._next_index
            self._next_index += 1
            self._queue.append(_Event(index, text, source))
        return index

    def step(self):
        """Run one scheduler step. Call start, step and close on the consumer thread."""
        if self._writer is None or self._closed:
            raise RuntimeError("Start an open session before stepping")
        runtime = self._runtime
        try:
            updates = self._ready
            self._ready = []
            if self._writer_done:
                updates.extend(self._acknowledge)
                self._acknowledge.clear()
            if updates:
                ids = self._protocol.injection(
                    [(event.source, decision) for event, decision in updates]
                )
                if self._injection_mode == "full_writer_prefill":
                    self._writer = runtime._rebuild_writer(self._writer, ids)
                else:
                    runtime._resume_writer(self._writer, ids)
                self._writer_done = False
            elif not self._writer_done and runtime._writer_waits(self._writer):
                raise RuntimeError("PG context budget exhausted before EOS")

            writer_length = (
                runtime.state.writer_length
                if self._writer_done and not updates
                else runtime._input_length(self._writer)
            )
            unresolved = []
            for event in list(self._active.values()):
                if (
                    writer_length + runtime._input_length(event.request_id)
                    > runtime.max_model_len
                ):
                    runtime._abort(event.request_id)
                    del self._active[event.role]
                    unresolved.append((event.index, "UNRESOLVED"))

            with self._queue_lock:
                available = runtime.max_active_events - len(self._active)
                admitted = [
                    self._queue.popleft()
                    for _ in range(min(len(self._queue), available))
                ]
            for event in admitted:
                ids = self._protocol.event_prompt(event.text, event.source)
                if (
                    not ids
                    or writer_length + len(ids) + self._max_event_tokens
                    > runtime.max_model_len
                ):
                    unresolved.append((event.index, "UNRESOLVED"))
                    continue
                self._active[event.role] = event
                event.request_id = runtime._add(event.role, ids, self._max_event_tokens)
            if self._writer_done and not updates and not self._active:
                return Step(decisions=tuple(unresolved))
            return self._consume(
                runtime._advance(),
                tuple(event.index for event, _ in updates),
                unresolved,
            )
        except BaseException:
            self.close()
            raise

    def _consume(self, generated, injected=(), unresolved=()):
        writer = generated.pop("writer", [])
        if writer:
            self._writer_tokens.extend(writer)
            self._writer_done = writer[-1] in self._runtime.eos_ids
        decisions = list(unresolved)
        for role, event in list(self._active.items()):
            tokens = generated.get(role)
            if not tokens:
                continue
            event.tokens.extend(tokens)
            finished = (
                len(event.tokens) >= self._max_event_tokens
                or tokens[-1] in self._runtime.eos_ids
            )
            interval = self._protocol.parse_interval
            decision = None
            if finished or (interval and len(event.tokens) % interval == 0):
                decision = self._protocol.parse(event.tokens)
            if decision is None and not finished:
                continue
            self._runtime._abort(event.request_id)
            del self._active[role]
            action = decision.action if decision is not None else "UNRESOLVED"
            decisions.append((event.index, action))
            if action in ("PREEMPT", "VERIFY"):
                self._ready.append((event, decision))
            elif action == "ACKNOWLEDGE":
                self._acknowledge.append((event, decision))
        return Step(tuple(writer), tuple(decisions), injected)

    @property
    def has_work(self):
        with self._queue_lock:
            return bool(
                not self._closed
                and self._writer is not None
                and (
                    not self._writer_done
                    or self._queue
                    or self._active
                    or self._ready
                    or self._acknowledge
                )
            )

    @property
    def writer_token_ids(self):
        return tuple(self._writer_tokens)

    @property
    def writer_text(self):
        return self._protocol.tokenizer.decode(
            self._writer_tokens, skip_special_tokens=True
        )

    def close(self):
        with self._queue_lock:
            if self._closed:
                return
            self._closed = True
            self._queue.clear()
        runtime = self._runtime
        for request_id in list(runtime.state.request_roles):
            runtime._abort(request_id)
        runtime.state.reset_session()
        self._active.clear()
        self._ready.clear()
        self._acknowledge.clear()
        runtime._session = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
