import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from reflexmind.protocol import Decision
from reflexmind.runtime import ReflexMind
from reflexmind.session import Session

from test_session import Runtime


class WriterRebuildTests(unittest.TestCase):
    def make_runtime(self, pending):
        runtime = object.__new__(ReflexMind)
        runtime.max_model_len = 16
        runtime.eos_ids = {0}
        runtime._full_writer_prefill = None
        writer = SimpleNamespace(
            num_output_placeholders=0,
            num_computed_tokens=4,
            all_token_ids=[10, 11, 20, 21, pending],
        )
        evaluator = object()
        requests = {"old-writer": writer, "event-0": evaluator}
        runtime.scheduler = SimpleNamespace(requests=requests)

        def abort(request_ids):
            for request_id in request_ids:
                del requests[request_id]

        runtime.engine = SimpleNamespace(
            engine_core=SimpleNamespace(abort_requests=Mock(side_effect=abort))
        )
        runtime.state = SimpleNamespace(
            request_roles={"old-writer": "writer", "event-0": "event-0"},
            writer_views={"layer": ([1], 4)},
            writer_length=4,
        )
        runtime._add = Mock(return_value="new-writer")
        return runtime, evaluator

    def test_rebuild_retains_the_pending_body_token_and_previous_history(self):
        runtime, evaluator = self.make_runtime(pending=22)

        self.assertEqual(runtime._rebuild_writer("old-writer", [30, 31]), "new-writer")

        runtime._add.assert_called_once_with(
            "writer", [10, 11, 20, 21, 22, 30, 31], 8, fresh_prefix=True
        )
        runtime.engine.engine_core.abort_requests.assert_called_once_with(
            ["old-writer"]
        )
        self.assertIs(runtime.scheduler.requests["event-0"], evaluator)
        self.assertEqual(runtime.state.request_roles, {"event-0": "event-0"})
        self.assertEqual(runtime.state.writer_views, {})
        self.assertEqual(runtime.state.writer_length, 0)
        self.assertEqual(runtime._full_writer_prefill, ("new-writer", 7))

    def test_rebuild_omits_the_pending_eos(self):
        runtime, _ = self.make_runtime(pending=0)

        runtime._rebuild_writer("old-writer", [30, 31])

        runtime._add.assert_called_once_with(
            "writer", [10, 11, 20, 21, 30, 31], 9, fresh_prefix=True
        )

    def test_rebuild_rejects_context_overflow_before_releasing_the_writer(self):
        runtime, _ = self.make_runtime(pending=22)
        runtime.max_model_len = 8

        with self.assertRaisesRegex(ValueError, "context"):
            runtime._rebuild_writer("old-writer", [30, 31])

        runtime.engine.engine_core.abort_requests.assert_not_called()
        runtime._add.assert_not_called()
        self.assertIn("old-writer", runtime.scheduler.requests)

    def test_rebuild_rejects_a_cached_or_missing_writer_row(self):
        runtime, _ = self.make_runtime(pending=22)
        runtime._full_writer_prefill = ("new-writer", 7)
        host = SimpleNamespace(
            request_ids=("event-0", "new-writer"),
            starts=(0, 1, 8),
            lengths=(13, 7),
        )
        runtime._verify_writer_prefill(host)

        host.starts = (0, 1, 2)
        with self.assertRaisesRegex(RuntimeError, "entire context"):
            runtime._verify_writer_prefill(host)

        host.request_ids = ("event-0",)
        with self.assertRaisesRegex(RuntimeError, "was not scheduled"):
            runtime._verify_writer_prefill(host)


class RebuildingRuntime(Runtime):
    def _rebuild_writer(self, writer, ids):
        self.rebuilds.append((writer, ids))
        self.lengths["writer"] += len(ids)
        self._abort(writer)
        self.state.request_roles["rebuilt-writer"] = "writer"
        return "rebuilt-writer"

    def _input_length(self, request_id):
        return super()._input_length(self.state.request_roles[request_id])


class FullPrefillSessionTests(unittest.TestCase):
    def test_intervention_rebuilds_only_the_writer_on_the_next_step(self):
        runtime = RebuildingRuntime(
            [
                {"writer": [11]},
                {"writer": [12], "event-0": [51], "event-1": [71]},
                {"writer": [13], "event-0": [52]},
            ],
            {71: Decision("PREEMPT", "A")},
        )
        runtime.rebuilds = []
        runtime.state.reset_session = runtime.reset
        session = Session(
            runtime, max_event_tokens=8, injection_mode="full_writer_prefill"
        )
        runtime._session = session
        with session:
            session.start([])
            session.submit_event("1")
            resolved = session.submit_event("2")
            result = session.step()
            self.assertEqual(result.decisions, ((resolved, "PREEMPT"),))
            self.assertEqual(result.injected, ())
            self.assertEqual(runtime.rebuilds, [])

            self.assertEqual(session.step().injected, (resolved,))
            self.assertEqual(runtime.rebuilds, [("writer", [91])])
            self.assertEqual(runtime.updates, [])
            self.assertEqual(session.writer_token_ids, (11, 12, 13))
            self.assertEqual(
                runtime.state.request_roles,
                {"event-0": "event-0", "rebuilt-writer": "writer"},
            )
