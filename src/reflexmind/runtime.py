"""Single-GPU vLLM runtime for a persistent PG and private UE requests."""

import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock
from types import MethodType
from uuid import uuid4

from .host_metadata import attach_metadata, snapshot_runner
from .model_config import identify_model
from .protocol import ModelProtocol
from .session import Session

_ENGINE_LOCK = Lock()
_VLLM_VERSION = "0.32.0"
_FLASHINFER_VERSION = "0.7.0.post1"


class ReflexMind:
    """Own a vLLM engine and open one live PG session at a time."""

    def __init__(
        self,
        model_path,
        *,
        max_model_len=4096,
        max_active_events=2,
        kv_cache_memory_bytes=None,
    ):
        if max_model_len < 16 or max_active_events < 1:
            raise ValueError(
                "Use a context limit of at least 16 and at least one active event"
            )
        model_path = Path(model_path).expanduser().resolve()
        config = json.loads((model_path / "config.json").read_text())
        self.kind, text = identify_model(config)
        self.max_model_len = max_model_len
        self.max_active_events = max_active_events
        self._session = None
        self._closed = False
        self.engine = None
        self._full_writer_prefill = None

        for package, expected in (
            ("vllm", _VLLM_VERSION),
            ("flashinfer-python", _FLASHINFER_VERSION),
        ):
            try:
                actual = version(package)
            except PackageNotFoundError:
                actual = "missing"
            if actual != expected:
                raise RuntimeError(f"Requires {package}=={expected} (found {actual})")

        if not _ENGINE_LOCK.acquire(blocking=False):
            raise RuntimeError("Only one ReflexMind engine can run in a process")
        self._engine_env = {
            name: os.environ.get(name)
            for name in ("VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_USE_V2_MODEL_RUNNER")
        }
        try:
            self._initialize(model_path, text, kv_cache_memory_bytes)
        except BaseException:
            try:
                if self.engine is not None:
                    self.engine.engine_core.shutdown()
            finally:
                self._release_engine()
            raise

    def _initialize(self, model_path, text, kv_cache_memory_bytes):
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Select one CUDA device with CUDA_VISIBLE_DEVICES")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("The selected CUDA device must support BF16")

        os.environ.update(
            VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_USE_V2_MODEL_RUNNER="0"
        )
        from vllm import EngineArgs, LLMEngine

        from .backend import BACKEND_NAME, STATE

        self.state = STATE
        STATE.kind = self.kind
        STATE.config = text
        STATE.layer_rope.clear()
        STATE.max_model_len = self.max_model_len
        rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
        theta = rope.get("rope_theta", text.get("rope_theta"))
        if theta is None and self.kind != "gemma4":
            raise ValueError("The checkpoint must specify its text RoPE base")
        STATE.theta = float(theta) if theta is not None else None
        if kv_cache_memory_bytes is None:
            kv_cache_memory_bytes = (12 if self.kind == "gemma4" else 2) * 2**30
        if kv_cache_memory_bytes < 1:
            raise ValueError("kv_cache_memory_bytes must be positive")
        slots = self.max_active_events + 1
        args = EngineArgs(
            model=str(model_path),
            dtype="bfloat16",
            enforce_eager=True,
            tensor_parallel_size=1,
            max_model_len=self.max_model_len,
            max_num_seqs=slots,
            max_num_batched_tokens=self.max_model_len * slots,
            enable_prefix_caching=True,
            attention_backend=BACKEND_NAME,
            kv_cache_memory_bytes=kv_cache_memory_bytes,
            trust_remote_code=self.kind == "internvl3_5",
            disable_hybrid_kv_cache_manager=self.kind == "gemma4",
            disable_log_stats=True,
            async_scheduling=False,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        self.engine = LLMEngine.from_engine_args(args)
        self.core = self.engine.engine_core.engine_core
        self.scheduler = self.core.scheduler
        self.runner = self.core.model_executor.driver_worker.worker.model_runner
        if len(self.runner.kv_cache_config.kv_cache_groups) != 1:
            raise RuntimeError("The runtime requires one KV cache group")

        tokenizer = self.engine.get_tokenizer()
        self.protocol = ModelProtocol(self.kind, tokenizer)
        generation_file = model_path / "generation_config.json"
        generation = (
            json.loads(generation_file.read_text()) if generation_file.is_file() else {}
        )
        eos = (
            generation.get("eos_token_id")
            or text.get("eos_token_id")
            or tokenizer.eos_token_id
        )
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        if None in self.eos_ids:
            raise ValueError("The checkpoint must define an EOS token")
        self._install_metadata_hook()

    def _install_metadata_hook(self):
        original = self.runner._build_attention_metadata

        def metadata(runner, *args, **kwargs):
            for request_id in self.state.request_roles:
                request = self.scheduler.requests.get(request_id)
                if request is not None and request.num_preemptions:
                    raise RuntimeError(
                        "KV allocation exhausted. Increase cache memory or reduce context/concurrency."
                    )
            count = kwargs.get(
                "num_reqs", args[1] if len(args) > 1 else runner.input_batch.num_reqs
            )
            ids = tuple(runner.input_batch.req_ids[:count])
            self.state.batch_ids = ids
            result = original(*args, **kwargs)
            self.state.epoch += 1
            host = snapshot_runner(runner, ids, self.state.epoch)
            self._verify_writer_prefill(host)
            attach_metadata(result[0], host)
            return result

        self.runner._build_attention_metadata = MethodType(metadata, self.runner)

    def _verify_writer_prefill(self, host):
        if self._full_writer_prefill is None:
            return
        writer, expected_length = self._full_writer_prefill
        if writer not in host.request_ids:
            raise RuntimeError("The rebuilt PG was not scheduled for prefill")
        row = host.request_ids.index(writer)
        query_length = host.starts[row + 1] - host.starts[row]
        if host.lengths[row] != expected_length or query_length != expected_length:
            raise RuntimeError("PG rebuild must prefill its entire context")

    def session(self, *, max_event_tokens=256, injection_mode="incremental"):
        if self._closed or self._session is not None:
            raise RuntimeError("An open engine with no active session is required")
        if self.scheduler.requests:
            raise RuntimeError("The previous session still owns engine requests")
        session = Session(self, max_event_tokens, injection_mode=injection_mode)
        self.state.reset_session()
        self._session = session
        return session

    def _request(self, request_id, ids, budget, *, resumable):
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=0,
            max_tokens=budget,
            ignore_eos=True,
            stop_token_ids=sorted(self.eos_ids),
            detokenize=False,
        )
        request = self.engine.input_processor.process_inputs(
            request_id,
            {"prompt_token_ids": list(ids)},
            params,
            supported_tasks=self.engine.get_supported_tasks(),
        )
        request.resumable = resumable
        return request

    def _add(self, role, ids, budget, *, fresh_prefix=False):
        external_id = f"writer-rebuild-{uuid4().hex}" if fresh_prefix else role
        request = self._request(external_id, ids, budget, resumable=(role == "writer"))
        self.engine.input_processor.assign_request_id(request)
        request_id = request.request_id
        native, wave = self.core.preprocess_add_request(request)
        if role != "writer" or fresh_prefix:
            # A private prefix depends on the active PG, even if its token
            # sequence matches another event. A rebuilt PG also needs fresh
            # pages for its entire prefix. Scope the cache hashes to this request.
            original = native._block_hasher
            salt = request_id.encode()

            def hash_private(req):
                return [
                    hashlib.sha256(salt + block).digest() for block in original(req)
                ]

            native._block_hasher = hash_private
            native.block_hashes = []
            native.update_block_hashes()
        self.state.request_roles[request_id] = role
        self.core.add_request(native, wave)
        return request_id

    def _advance(self):
        result = self.engine.engine_core.get_output()
        outputs = {
            self.state.request_roles[output.request_id]: list(output.new_token_ids)
            for output in result.outputs
            if output.new_token_ids
        }
        if self._full_writer_prefill is not None:
            if "writer" not in outputs:
                raise RuntimeError(
                    "PG prefill did not produce a continuation token"
                )
            self._full_writer_prefill = None
        return outputs

    def _writer_waits(self, writer):
        from vllm.v1.request import RequestStatus

        return (
            self.scheduler.requests[writer].status
            == RequestStatus.WAITING_FOR_STREAMING_REQ
        )

    def _input_length(self, request_id):
        return len(self.scheduler.requests[request_id].all_token_ids)

    def _writer_intervention(self, writer, injection):
        request = self.scheduler.requests[writer]
        if request.num_output_placeholders:
            raise RuntimeError("PG resume requires a synchronous token boundary")
        computed = request.num_computed_tokens
        pending = list(request.all_token_ids[computed:])
        if len(pending) > 1:
            raise RuntimeError("PG has more than one token pending")
        retained = [] if pending and pending[0] in self.eos_ids else pending
        chunk = retained + injection
        expected = list(request.all_token_ids[:computed]) + chunk
        budget = self.max_model_len - len(expected) - 1
        if not chunk or budget < 1:
            raise ValueError(
                "PG context is too short for the intervention and continuation"
            )
        return request, chunk, expected, budget

    def _resume_writer(self, writer, injection):
        from vllm.v1.request import RequestStatus

        request, chunk, expected, budget = self._writer_intervention(writer, injection)

        if request.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
            if request not in self.scheduler.running:
                raise RuntimeError("PG is not at a safe scheduling boundary")
            self.scheduler.running.remove(request)
            request.status = RequestStatus.FINISHED_LENGTH_CAPPED
            if self.scheduler._handle_stopped_request(request):
                raise RuntimeError("PG pages could not be retained")
        request.prompt_token_ids = list(request.prompt_token_ids)
        self.engine.engine_core.add_request(
            self._request(writer, chunk, budget, resumable=True)
        )
        resumed = self.scheduler.requests[writer]
        if resumed is not request or list(resumed.all_token_ids) != expected:
            raise RuntimeError(
                "PG resume changed the retained request or token history"
            )

    def _rebuild_writer(self, writer, injection):
        _, _, expected, budget = self._writer_intervention(writer, injection)
        self._abort(writer)
        # Other UEs retain their own requests and private pages. The
        # attention backend publishes the new PG view on the next forward.
        self.state.writer_views.clear()
        self.state.writer_length = 0
        rebuilt = self._add("writer", expected, budget, fresh_prefix=True)
        self._full_writer_prefill = rebuilt, len(expected)
        return rebuilt

    def _abort(self, request_id):
        if request_id in self.scheduler.requests:
            self.engine.engine_core.abort_requests([request_id])
        self.state.request_roles.pop(request_id, None)
        if (
            self._full_writer_prefill is not None
            and self._full_writer_prefill[0] == request_id
        ):
            self._full_writer_prefill = None

    def _release_engine(self):
        for name, value in self._engine_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        _ENGINE_LOCK.release()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            try:
                if self._session is not None:
                    self._session.close()
            finally:
                self.engine.engine_core.shutdown()
        finally:
            self._release_engine()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
