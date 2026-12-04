"""Explicit text-architecture contracts for the shared-KV backend."""

import re
import torch


def identify_model(config):
    architecture = config.get("architectures", [])
    if architecture == ["Qwen3VLForConditionalGeneration"]:
        kind, text = "qwen3vl", config["text_config"]
    elif architecture == ["InternVLChatModel"]:
        kind, text = "internvl3_5", config["llm_config"]
        if text.get("architectures") != ["Qwen3ForCausalLM"]:
            raise NotImplementedError(
                "Only the InternVL Qwen3 language backbone is supported"
            )
    elif architecture == ["Gemma4ForConditionalGeneration"]:
        kind, text = "gemma4", config["text_config"]
        if text.get("num_kv_shared_layers", 0):
            raise NotImplementedError(
                "Cross-layer KV sharing requires separate validation"
            )
        if text.get("enable_moe_block") or text.get("num_experts"):
            raise NotImplementedError("Only the dense Gemma4 architecture is supported")
        for layer_type in text["layer_types"]:
            params = text["rope_parameters"][layer_type]
            if params.get("rope_type", "default") not in ("default", "proportional"):
                raise NotImplementedError("Dynamic Gemma RoPE is not supported")
    else:
        raise NotImplementedError("Unsupported text architecture: " + str(architecture))
    if config.get("quantization_config") or text.get("quantization_config"):
        raise NotImplementedError("Quantized model configurations are not supported")
    if kind != "gemma4":
        rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
        if (
            rope.get("rope_type", rope.get("type", "default")) != "default"
            or text.get("partial_rotary_factor", 1.0) != 1.0
        ):
            raise NotImplementedError(
                "Scaled, dynamic or partial-head RoPE is not supported for this architecture"
            )
    return kind, text


def gemma_layer_parameters(text, layer_name, device):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", layer_name)
    if not match:
        raise ValueError("Cannot identify Gemma layer: " + layer_name)
    index = int(match[1])
    layer_type = text["layer_types"][index]
    params = text["rope_parameters"][layer_type]
    dim = (
        text["global_head_dim"] if layer_type == "full_attention" else text["head_dim"]
    )
    theta = params.get("rope_theta", 10000.0)
    freq = theta ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    if params.get("rope_type") == "proportional":
        count = int(params.get("partial_rotary_factor", 1.0) * dim // 2)
        freq[count:] = 0
        freq /= params.get("factor", 1.0)
    window = text["sliding_window"] if layer_type == "sliding_attention" else None
    return index, freq, window


def segment_mask(query_length, key_start, key_end, query_start, window, causal, device):
    """Mask in one segment's RoPE coordinates as the PG grows."""
    if window is None:
        return None
    q = torch.arange(query_start, query_start + query_length, device=device)[:, None]
    k = torch.arange(key_start, key_end, device=device)[None, :]
    mask = k > q - window
    if causal:
        mask = mask & (k <= q)
    return mask
