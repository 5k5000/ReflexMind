"""vLLM V1 KV storage with FlashInfer attention over live request views."""

import torch
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
)
from vllm.v1.attention.backends.registry import register_backend

from .attention import Segment, attend
from .model_config import gemma_layer_parameters, segment_mask


BACKEND_NAME = "REFLEXMIND_SHARED_KV"


class AttentionState:
    def __init__(self):
        self.kind = None
        self.config = None
        self.theta = None
        self.max_model_len = None
        self.layer_rope = {}
        self.epoch = 0
        self.reset_session()

    def reset_session(self):
        self.request_roles = {}
        self.batch_ids = ()
        self.writer_views = {}
        self.writer_length = 0


STATE = AttentionState()


class SharedKVImpl(FlashAttentionImpl):
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if attn_metadata is None:
            return output.fill_(0)
        if (
            output_scale is not None
            or output_block_scale is not None
            or self.logits_soft_cap
            or self.alibi_slopes is not None
            or self.sinks is not None
            or self.kv_cache_dtype not in ("auto", "bfloat16", "float16")
        ):
            raise NotImplementedError("Unsupported attention configuration")
        inv_freq, window = None, None
        layer_name = layer.layer_name
        if STATE.kind == "gemma4":
            if layer_name not in STATE.layer_rope:
                STATE.layer_rope[layer_name] = gemma_layer_parameters(
                    STATE.config, layer_name, query.device
                )
            _, inv_freq, window = STATE.layer_rope[layer_name]
        expected_window = (window - 1, 0) if window is not None else (-1, -1)
        if self.sliding_window != expected_window:
            raise RuntimeError(
                "Attention window does not match the model configuration"
            )

        # vLLM 0.32 stores (pages, KV heads, page slots, 2 * head size).
        if kv_cache.ndim != 4 or kv_cache.shape[-1] != 2 * self.head_size:
            raise RuntimeError("Unexpected vLLM 0.32 KV cache layout")
        block_size = kv_cache.shape[2]
        host = getattr(attn_metadata, "_reflexmind_host", None)
        if (
            host is None
            or host.epoch != STATE.epoch
            or host.request_ids != STATE.batch_ids
            or host.block_size != block_size
        ):
            raise RuntimeError("Missing or stale attention metadata")

        roles = [STATE.request_roles[request_id] for request_id in host.request_ids]
        if "writer" in roles:
            row = roles.index("writer")
            STATE.writer_views[layer_name] = host.tables[row], host.lengths[row]
            STATE.writer_length = host.lengths[row]

        # vLLM has already written all scheduled rows' K/V. PG pages stay
        # allocated after EOS while its resumable request is retained.
        key_pool, value_pool = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)

        def segment(table, length, q, query_start, delta, causal):
            positions = torch.arange(length, device=q.device)
            pages = torch.tensor(table, device=q.device, dtype=torch.long)[
                positions // block_size
            ]
            slots = positions % block_size
            mask = segment_mask(
                len(q), 0, length, query_start + delta, window, causal, q.device
            )
            return Segment(
                key_pool[pages, slots].contiguous(),
                value_pool[pages, slots].contiguous(),
                delta,
                causal,
                mask,
            )

        for row, (role, length, table) in enumerate(
            zip(roles, host.lengths, host.tables)
        ):
            start, end = host.starts[row : row + 2]
            q = query[start:end].reshape(-1, self.num_heads, self.head_size)
            query_start = length - len(q)
            private = segment(table, length, q, query_start, 0, True)
            segments = [private]
            if role != "writer":
                writer_table, writer_len = STATE.writer_views[layer_name]
                if length + writer_len > STATE.max_model_len:
                    raise ValueError(
                        "Logical event view exceeds the model context limit"
                    )
                shared = segment(
                    writer_table, writer_len, q, query_start, writer_len, False
                )
                segments = [shared, private]
            dtype = torch.float16 if STATE.kind == "gemma4" else q.dtype
            result = attend(
                q,
                segments,
                self.scale,
                theta=STATE.theta,
                inv_freq=inv_freq,
                output_dtype=dtype,
            )
            target = output[start:end]
            target.copy_(result.reshape_as(target))
        return output


@register_backend(BACKEND_NAME)
class SharedKVBackend(FlashAttentionBackend):
    @staticmethod
    def get_name():
        return BACKEND_NAME

    @staticmethod
    def get_impl_cls():
        return SharedKVImpl
