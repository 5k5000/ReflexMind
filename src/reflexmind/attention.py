"""Segmented attention over live PG KV pages in vLLM."""

from dataclasses import dataclass

import torch


@dataclass
class Segment:
    key: torch.Tensor
    value: torch.Tensor
    query_delta: int
    causal: bool
    mask: torch.Tensor | None = None


def rotate_query(query, delta, theta, inv_freq=None):
    """Move the query into the PG segment's logical coordinates."""
    if delta == 0:
        return query
    dim = query.shape[-1]
    if inv_freq is None:
        inv_freq = theta ** (-torch.arange(0, dim, 2, device=query.device) / dim)
    angle = torch.cat((inv_freq, inv_freq)) * delta
    part = query.float()
    half = torch.cat((-part[..., dim // 2 :], part[..., : dim // 2]), dim=-1)
    return (part * angle.cos() + half * angle.sin()).to(query.dtype)


def attend(query, segments, scale, *, theta, inv_freq, output_dtype):
    """Merge segment outputs using their log-sum-exp normalizers."""
    import flashinfer

    result, normalizer = None, None
    for segment in segments:
        q = rotate_query(query, segment.query_delta, theta, inv_freq).contiguous()
        options = {}
        if segment.mask is not None or query.shape[-1] > 256:
            options["backend"] = "fa2"
        out, lse = flashinfer.single_prefill_with_kv_cache_return_lse(
            q,
            segment.key,
            segment.value,
            causal=segment.causal and segment.mask is None,
            custom_mask=segment.mask,
            kv_layout="NHD",
            pos_encoding_mode="NONE",
            sm_scale=scale,
            o_dtype=output_dtype,
            **options,
        )
        if segment.mask is not None:
            out = torch.where(torch.isfinite(lse)[..., None], out, 0)
        if result is None:
            result, normalizer = out, lse
        else:
            result, normalizer = flashinfer.merge_state(result, normalizer, out, lse)
    return result.to(query.dtype)
