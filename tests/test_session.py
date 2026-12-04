import json
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

from reflexmind.protocol import (
    CHATML_END,
    EMPTY_THINK,
    Decision,
    ModelProtocol,
    parse_decision,
)
from reflexmind.session import Session


class Runtime:
    max_model_len = 128
    max_active_events = 2
    eos_ids = {0}

    def __init__(self, ticks, decisions):
        self.ticks = deque(ticks)
        self.state = SimpleNamespace(request_roles={}, writer_length=8)
        self.inputs = []
        self.lengths = {}
        self.released = []
        self.updates = []
        self.paused = False
        self.protocol = SimpleNamespace(
            writer_prompt=lambda messages: [1, 2, 3],
            event_prompt=lambda text, source: [20 + int(text)],
            parse=lambda tokens: decisions.get(tokens[-1]),
            parse_interval=1,
            injection=lambda updates: [
                90 + len(update.guidance) for _, update in updates
            ],
        )
        self._session = None

    def _add(self, role, ids, budget):
        self.inputs.append((role, ids))
        self.lengths[role] = len(ids)
        self.state.request_roles[role] = role
        return role

    def _advance(self):
        tick = self.ticks.popleft()
        for role, tokens in tick.items():
            self.lengths[role] += len(tokens)
        return tick

    def _input_length(self, role):
        return self.lengths[role]

    def _writer_waits(self, writer):
        return self.paused

    def _resume_writer(self, writer, ids):
        self.updates.append((writer, ids))
        self.lengths[writer] += len(ids)
        self.paused = False

    def _abort(self, request_id):
        self.released.append(request_id)
        self.state.request_roles.pop(request_id)

    def reset(self):
        self.state.request_roles.clear()


class SessionTests(unittest.TestCase):
    def make_session(self, ticks, decisions, budget=8):
        runtime = Runtime(ticks, decisions)
        runtime.state.reset_session = runtime.reset
        session = Session(runtime, budget)
        runtime._session = session
        session.start([])
        return runtime, session

    def test_late_join_private_admission_and_next_step_intervention(self):
        runtime, session = self.make_session(
            [
                {"writer": [11]},
                {"writer": [12], "event-0": [51]},
                {"writer": [13], "event-0": [52], "event-1": [71]},
                {"writer": [14], "event-0": [53]},
            ],
            {71: Decision("VERIFY", "A")},
        )
        first = session.submit_event("1")
        session.step()
        second = session.submit_event("2")
        result = session.step()
        self.assertEqual(result.decisions, ((second, "VERIFY"),))
        self.assertEqual(result.writer_token_ids, (13,))
        self.assertEqual(result.injected, ())
        self.assertEqual(runtime.released, ["event-1"])
        self.assertIn(f"event-{first}", runtime.state.request_roles)
        self.assertEqual(
            runtime.inputs,
            [("writer", [1, 2, 3]), ("event-0", [21]), ("event-1", [22])],
        )
        self.assertEqual(session.step().injected, (second,))
        self.assertEqual(runtime.updates, [("writer", [91])])
        self.assertEqual(session.writer_token_ids, (11, 12, 13, 14))
        session.close()

    def test_ack_waits_for_eos_and_ignore_never_injects(self):
        runtime, session = self.make_session(
            [
                {"writer": [11]},
                {"writer": [12], "event-0": [50], "event-1": [70]},
                {"writer": [0]},
                {"writer": [13]},
            ],
            {50: Decision("ACKNOWLEDGE", "OK"), 70: Decision("IGNORE", "")},
        )
        ack = session.submit_event("1")
        ignored = session.submit_event("2")
        self.assertEqual(
            session.step().decisions, ((ack, "ACKNOWLEDGE"), (ignored, "IGNORE"))
        )
        self.assertFalse(session.step().injected)
        self.assertTrue(session.has_work)
        self.assertEqual(session.step().injected, (ack,))
        self.assertEqual(runtime.updates, [("writer", [92])])
        session.close()

    def test_event_budget_without_valid_decision_is_unresolved(self):
        runtime, session = self.make_session(
            [{"writer": [11]}, {"writer": [0], "event-0": [90]}], {}, budget=1
        )
        index = session.submit_event("1")
        self.assertEqual(session.step().decisions, ((index, "UNRESOLVED"),))
        self.assertFalse(session.has_work)
        self.assertEqual(runtime.updates, [])
        session.close()

    def test_writer_budget_is_not_a_natural_eos(self):
        runtime, session = self.make_session(
            [{"writer": [11]}, {"writer": [12], "event-0": [90]}],
            {90: Decision("ACKNOWLEDGE", "OK")},
        )
        session.submit_event("1")
        session.step()
        runtime.paused = True
        with self.assertRaisesRegex(RuntimeError, "before EOS"):
            session.step()
        self.assertEqual(runtime.updates, [])
        self.assertFalse(runtime.state.request_roles)

    def test_resume_without_a_writer_sample_clears_the_old_eos(self):
        runtime, session = self.make_session(
            [
                {"writer": [11]},
                {"writer": [0], "event-0": [50]},
                {"event-1": [51]},
                {"writer": [0]},
                {"writer": [12]},
            ],
            {50: Decision("ACKNOWLEDGE", "A"), 51: Decision("ACKNOWLEDGE", "B")},
        )
        first = session.submit_event("1")
        session.step()
        second = session.submit_event("2")
        self.assertEqual(session.step().injected, (first,))
        self.assertEqual(session.step().injected, ())
        self.assertEqual(session.step().injected, (second,))
        session.close()

    def test_growth_can_end_an_event_before_the_next_model_forward(self):
        runtime, session = self.make_session(
            [{"writer": [11]}, {"writer": [12], "event-0": [51]}, {"writer": [13]}],
            {},
        )
        index = session.submit_event("1")
        session.step()
        runtime.lengths["writer"] = runtime.max_model_len - 1
        self.assertEqual(session.step().decisions, ((index, "UNRESOLVED"),))
        self.assertEqual(runtime.released, ["event-0"])
        self.assertEqual(session.writer_token_ids, (11, 12, 13))
        session.close()


class ProtocolTests(unittest.TestCase):
    def test_chatml_tool_injection_preserves_the_payload_and_thinking_boundary(self):
        qwen_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "name": "urgency_evaluator_update",
                    "arguments": {"decision": "VERIFY"},
                }
            ],
        }
        cases = (
            ("qwen3vl", "PREEMPT", []),
            ("qwen3vl", "VERIFY", [qwen_call]),
            ("internvl3_5", "PREEMPT", [{"role": "assistant", "content": ""}]),
        )
        fragment = "<|im_start|>assistant\n"
        guidance = "Switch to an indoor option."
        for kind, action, assistant_messages in cases:
            with self.subTest(model=kind, action=action):
                template = Mock(
                    return_value=fragment + ("<think>\n" if kind == "qwen3vl" else "")
                )
                tokenizer = SimpleNamespace(
                    apply_chat_template=template, encode=lambda text, **kwargs: text
                )
                protocol = ModelProtocol(kind, tokenizer)
                result = protocol.injection([("sensor", Decision(action, guidance))])

                template.assert_called_once()
                (messages,), options = template.call_args
                self.assertEqual(
                    options, {"tokenize": False, "add_generation_prompt": True}
                )
                self.assertEqual(messages[:-1], assistant_messages)
                self.assertEqual(messages[-1]["role"], "tool")
                self.assertEqual(
                    json.loads(messages[-1]["content"]),
                    {
                        "decision": action,
                        "source": "sensor",
                        "recommended_action": guidance,
                    },
                )
                self.assertEqual(result, CHATML_END + fragment + EMPTY_THINK)

    def test_verify_alias_and_incomplete_decision(self):
        expected = Decision("VERIFY", "Ask for confirmation.")
        for label in ("VERIFY", "PREEMPT_INQUIRE"):
            self.assertEqual(
                parse_decision(
                    '{"decision":"%s","recommended_action":"Ask for confirmation."}'
                    % label
                ),
                expected,
            )
        self.assertIsNone(parse_decision('<think>{"decision":"IGNORE"}'))
        self.assertIsNone(parse_decision('{"decision":"PREEMPT"}'))
        self.assertIsNone(
            parse_decision('{"decision":"PREEMPT","recommended_action":{"action":"Cancel."}}')
        )
        self.assertIsNone(parse_decision('{"decision":'))
        self.assertEqual(
            parse_decision('{"decision":"IGNORE"}'), Decision("IGNORE", "")
        )

    def test_gemma_uses_one_empty_thinking_channel(self):
        from reflexmind.protocol import GEMMA_EMPTY_THINK, GEMMA_TURN_END

        template = Mock(return_value="<bos>rendered" + GEMMA_EMPTY_THINK)
        tokenizer = SimpleNamespace(
            bos_token="<bos>",
            apply_chat_template=template,
            encode=lambda text, **kwargs: text,
        )
        protocol = ModelProtocol("gemma4", tokenizer)
        self.assertEqual(
            protocol.injection([("sensor", Decision("PREEMPT", "Change plan."))]),
            GEMMA_TURN_END + "rendered" + GEMMA_EMPTY_THINK,
        )
        (messages,), _ = template.call_args
        self.assertEqual(
            messages[0]["tool_calls"][0]["function"]["name"], "urgency_evaluator_update"
        )
        self.assertEqual(
            messages[1]["tool_responses"][0]["name"], "urgency_evaluator_update"
        )

    def test_qwen_prefills_empty_thinking_before_generating_a_decision(self):
        decision = '{"decision":"VERIFY","recommended_action":"Ask for confirmation."}'
        expected = Decision("VERIFY", "Ask for confirmation.")
        template = Mock(return_value="rendered")
        tokenizer = SimpleNamespace(
            decode=lambda text, **kwargs: text,
            encode=lambda text, **kwargs: text,
            apply_chat_template=template,
        )
        protocol = ModelProtocol("qwen3vl", tokenizer)
        protocol.writer_prompt([{"role": "user", "content": "Hello"}])
        (messages,), _ = template.call_args
        self.assertIn("urgency_evaluator_update", messages[0]["content"])
        prompt = protocol.event_prompt("Text event", "sensor")
        self.assertIn("Urgency Evaluator (UE)", prompt)
        self.assertIn("for an assistant that is already responding", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n" + EMPTY_THINK))
        self.assertEqual(protocol.parse(decision), expected)
        self.assertIsNone(protocol.parse(decision[:-1]))
        self.assertIsNone(protocol.parse("The correct decision is VERIFY."))
        self.assertIsNone(protocol.parse("<think>\n" + decision))
        self.assertEqual(
            protocol.parse('<think>\n{"decision":"IGNORE"}</think>\n' + decision),
            expected,
        )
