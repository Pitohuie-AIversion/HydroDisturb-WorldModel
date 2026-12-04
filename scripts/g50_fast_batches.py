"""Ordered Stage 1 training batches for the G50 cache with one shared geometry."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from flow3d.contracts import PhysicsContractError


def fast_batches(samples, batches, device, prefetch=True):
    """Yield trainer batches in the supplied order; only host packing runs in the worker."""
    device = torch.device(device)
    sequence = iter(batches)
    first = next(sequence, None)
    if first is None:
        return
    if not first:
        raise PhysicsContractError("cannot collate an empty Stage 1 batch")
    shared_geometry = samples[first[0]]["geometry"]
    single = shared_geometry.to(device)
    geometry_by_count = {}
    pin = device.type == "cuda"

    def pack(indices):
        if not indices:
            raise PhysicsContractError("cannot collate an empty Stage 1 batch")
        items = [samples[i] for i in indices]
        if any(item["geometry"] is not shared_geometry for item in items):
            raise PhysicsContractError("G50 fast batches require the shared geometry from the registered cache")
        count = len(items)
        batch = {}
        for key in ("spacing_m", "spacing_star"):
            values = np.asarray([item[key] for item in items], dtype=np.float64)
            if values.shape != (count, 3) or not np.isfinite(values).all() or (values <= 0).any():
                raise PhysicsContractError(f"{key} must have three positive finite values per frame")
            if not np.allclose(values, values[0], rtol=1e-6, atol=0):
                raise PhysicsContractError(f"mixed {key} in a Stage 1 batch")
            batch[key] = tuple(values[0].tolist())
        for key in ("norm_field", "b"):
            fields = [item[key] for item in items]
            if any(tensor.device.type != "cpu" or tensor.dtype != torch.float32 for tensor in fields):
                raise PhysicsContractError(f"G50 cache expects CPU FP32 tensors for {key}")
            # Pack directly into transfer storage. PyTorch retains pinned storage until DMA completes.
            host = torch.empty((count, *fields[0].shape), dtype=torch.float32, pin_memory=pin)
            batch[key] = torch.stack(fields, out=host)
        batch["meta"] = [
            {key: item[key] for key in ("case_id", "reynolds_number", "u0_m_s",
                                        "time_physical_s", "time_nondim_ctu", "step_index")}
            for item in items
        ]
        return batch

    def transfer(batch):
        count = len(batch["meta"])
        if count not in geometry_by_count:
            geometry_by_count[count] = single.unsqueeze(0).expand(count, -1, -1, -1, -1).contiguous()
        batch["geometry"] = geometry_by_count[count]
        for key in ("norm_field", "b"):
            batch[key] = batch[key].to(device, non_blocking=pin)
        return batch

    if prefetch:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="g50-pack") as pool:
            pending = pool.submit(pack, first)
            for indices in sequence:
                current = pending.result()
                pending = pool.submit(pack, indices)
                yield transfer(current)
            yield transfer(pending.result())
    else:
        yield transfer(pack(first))
        for indices in sequence:
            yield transfer(pack(indices))
