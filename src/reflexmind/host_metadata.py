"""Per-forward host snapshots of vLLM 0.32's existing CPU metadata mirrors.

Uses GPUModelRunner.query_start_loc.cpu, optimistic_seq_lens_cpu and
BlockTable.get_cpu_tensor(). No vLLM installation changes or new dependency.
The optimistic lengths are exact only in our synchronous, non-speculative mode.
See upstream v0.32.0 vllm/v1/{attention/backend,worker/gpu_model_runner,
worker/block_table}.py. Snapshots deliberately do not survive a metadata build.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HostBatchMetadata:
    epoch: int
    request_ids: tuple
    starts: tuple
    lengths: tuple
    tables: tuple
    block_size: int


def _host_tensor(tensor):
    if tensor.device.type != "cpu":
        raise RuntimeError("Expected a native CPU metadata mirror")
    return tensor


def snapshot_runner(runner, request_ids, epoch):
    config = runner.vllm_config
    if (
        config.speculative_config is not None
        or config.scheduler_config.async_scheduling
    ):
        raise NotImplementedError(
            "Exact host lengths require synchronous non-speculative execution"
        )
    if runner.dcp_world_size != 1 or config.parallel_config.tensor_parallel_size != 1:
        raise NotImplementedError(
            "Host metadata is validated only for single-device execution"
        )
    n = len(request_ids)
    block_table = runner.input_batch.block_table[0]
    block_size = block_table.block_size
    starts = tuple(_host_tensor(runner.query_start_loc.cpu)[: n + 1].tolist())
    lengths = tuple(_host_tensor(runner.optimistic_seq_lens_cpu)[:n].tolist())
    native_tables = _host_tensor(block_table.get_cpu_tensor())
    tables = []
    for row, end in enumerate(lengths):
        blocks = (end + block_size - 1) // block_size
        if end <= 0 or blocks > int(block_table.num_blocks_per_row[row]):
            raise RuntimeError("Live context exceeds the native CPU page allocation")
        tables.append(tuple(native_tables[row, :blocks].tolist()))
    if (
        len(starts) != n + 1
        or starts[0] != 0
        or any(a >= b for a, b in zip(starts, starts[1:]))
    ):
        raise RuntimeError("Unsupported empty or malformed query rows")
    return HostBatchMetadata(
        epoch, tuple(request_ids), starts, lengths, tuple(tables), block_size
    )


def attach_metadata(per_layer, host):
    """Attach one immutable host snapshot to the step's attention layers."""
    if not isinstance(per_layer, dict):
        raise NotImplementedError("Microbatched attention metadata is not validated")
    seen = set()
    for metadata in per_layer.values():
        if metadata is None or id(metadata) in seen:
            continue
        seen.add(id(metadata))
        n = len(host.request_ids)
        if (
            metadata.query_start_loc.shape[0] != n + 1
            or metadata.seq_lens.shape[0] != n
            or metadata.block_table.shape[0] != n
        ):
            raise RuntimeError(
                "Padded or sliced metadata requires a separate host snapshot"
            )
        metadata._reflexmind_host = host
