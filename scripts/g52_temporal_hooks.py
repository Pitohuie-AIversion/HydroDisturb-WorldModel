"""Observe the G52 registered rollout without replacing its clock or attention computation."""

from collections import Counter
from contextlib import ExitStack, closing
from math import prod

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

import evaluate_g43_rollout as native
from flow3d.contracts import condition_cadence


class _AttentionObserver(TorchFunctionMode):
    """Observe the functional attention call: module hooks alone cannot inspect its K/V."""

    def __init__(self, observe):
        self.observe = observe

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.scaled_dot_product_attention:
            self.observe(args, kwargs)
        return func(*args, **kwargs)


def _require(condition, message):
    if not condition:
        raise RuntimeError(f"G52 temporal hook check failed: {message}")


@torch.inference_mode()
def run_temporal(model, history_z, history_b, cond, issue_time, horizon, seed):
    """Run one registered member, returning a receipt and batched (z,b) at selected leads."""
    _require(not model.training and model.candidate_conditions and model.ode_steps == 4,
             "expected the eval-mode G52 candidate with four Euler evaluations")
    _require(horizon >= 1 and tuple(history_b.shape) == (1, 4, 6)
             and history_z.ndim == 6 and history_z.shape[:3] == (1, 4, 256),
             "expected a single four-frame observed window")
    width = model.width
    cells = prod(history_z.shape[-3:])
    tokens = cells + 5
    dt = condition_cadence(cond, "dt_phys_s", required=True)
    dt_ctu = condition_cadence(cond, "dt_ctu", required=True)
    checkpoints = {lead for lead in (1, 2, 3, 100, horizon) if lead <= horizon}
    kept, samples = {}, {}
    expected_z, expected_b = history_z, history_b
    step = {}
    totals = Counter()
    lead = 1

    def see_conditions(module, args, kwargs, out):
        conditions, z, b = args
        calls = step["calls"]
        calls["condition_prefix"] += 1
        length = calls["condition_prefix"]
        _require(length <= 4 and z.shape[1] == b.shape[1] == length, "causal prefix length")
        _require(conditions[0] is cond and kwargs["origin_times_s"] == [issue_time]
                 and kwargs["target_times_s"] == [issue_time + lead * dt], "issue or action lookup time")
        _require(tuple(out.shape) == (1, 5, 256), "condition slots")
        # The first three prefixes must be leading views of the same real FIFO that we
        # compare in full on the fourth call. A shape by itself would miss stale frames.
        step["prefix_views"].append((z.data_ptr(), z.stride(), b.data_ptr(), b.stride()))
        if length == 4:
            _require(len(set(step["prefix_views"])) == 1, "prefixes refer to different histories")
            _require(torch.equal(z, expected_z), f"H{lead} latent FIFO differs from prior yields")
            _require(torch.equal(b, expected_b), f"H{lead} background FIFO differs from prior yields")
        step["condition_outputs"].append(out)

    def see_projection(module, args, out):
        _require(torch.equal(args[0], torch.stack(step["condition_outputs"], dim=1)),
                 "frame slots do not carry their own condition outputs")
        step["slots"] = out + model.dynamics.slot_embedding

    def see_clock(module, args, out):
        # Forward hooks receive the effective input after the rollout's own H2 pre-hook.
        effective = min(lead, 2)
        clock = args[0].flatten()
        reference = clock.new_tensor(dt_ctu) * torch.arange(effective - 4, effective, device=clock.device)
        _require(torch.equal(clock, reference), f"H{lead} effective history clock")
        step["clock_embedding"] = out
        step["clock_values"] = clock
        step["calls"]["history_clock"] += 1

    def see_packed(module, args):
        packed = args[0]
        _require(tuple(packed.shape) == (4, tokens, width), "spatial sequence length")
        slots = step["slots"].to(packed.dtype) + step["clock_embedding"].to(packed.dtype)[:, :, None]
        _require(torch.equal(packed[:, -5:], slots[0]), "five condition tokens do not enter Clean Track")
        step["calls"]["clean_spatial"] += 1

    def see_memory(module, args, out):
        _require(tuple(out.shape) == (1, 4 * tokens, 2 * width), "projected history K/V")
        k, v = out.chunk(2, dim=-1)
        # Check both data start and striding of the tensors consumed by Query attention.
        step["kv_views"] = [
            (part.data_ptr(), (1, model.num_heads, 4 * tokens, width // model.num_heads),
             (part.stride(0), width // model.num_heads, part.stride(1), 1))
            for part in (k, v)
        ]
        step["calls"]["build_kv"] += 1

    def see_attention(args, kwargs):
        q, k, v = args[:3]
        if kwargs.get("is_causal", False):
            _require(q.shape[-2] == 4 and q.shape[0] == tokens, "temporal causal attention")
            step["calls"]["clean_causal"] += 1
        elif q.shape[-2] == cells and k.shape[-2] == 4 * tokens:
            _require("kv_views" in step, "query before history K/V")
            for actual, (pointer, shape, stride) in zip((k, v), step["kv_views"], strict=True):
                # The batch dimension is singleton; its chosen stride has no effect.
                _require(actual.data_ptr() == pointer and tuple(actual.shape) == shape
                         and actual.stride()[1:] == stride[1:], "Query K/V differ from this step's projection")
            step["calls"]["query_reused_kv"] += 1

    def see_euler_time(module, args, out):
        index = step["calls"]["euler_time"]
        _require(torch.equal(args[0][:, 0], args[0].new_tensor([index / 4])), "Euler flow time")
        step["calls"]["euler_time"] += 1

    hooks = (
        (model.conditions, "forward", see_conditions),
        (model.dynamics.condition_in, "forward", see_projection),
        (model.history_clock, "forward", see_clock),
        (model.dynamics.spatial, "pre", see_packed),
        (model.dynamics.memory_kv, "forward", see_memory),
        (model.flow_time, "forward", see_euler_time),
    )
    def hook_state():
        return [(tuple(module._forward_hooks), tuple(module._forward_pre_hooks)) for module, _, _ in hooks]

    baseline_hooks = hook_state()
    expected_counts = Counter(condition_prefix=4, history_clock=1, clean_spatial=1, clean_causal=1,
                              build_kv=1, query_reused_kv=4, euler_time=4)
    with ExitStack() as stack:
        for module, kind, callback in hooks:
            if kind == "pre":
                handle = module.register_forward_pre_hook(callback)
            else:
                handle = module.register_forward_hook(callback, with_kwargs=(module is model.conditions))
            stack.callback(handle.remove)
        stream = stack.enter_context(closing(native.rollout(model, history_z, history_b, cond, issue_time, horizon, seed)))
        stack.enter_context(_AttentionObserver(see_attention))
        for lead in range(1, horizon + 1):
            step = {"calls": Counter(), "prefix_views": [], "condition_outputs": []}
            observed_lead, z, b = next(stream)
            _require(lead == observed_lead and step["calls"] == expected_counts,
                     f"H{lead} unexpected calls {dict(step['calls'])}")
            _require(torch.isfinite(z).all() and torch.isfinite(b).all() and (b[:, 4:] > 0).all(),
                     f"H{lead} invalid predicted state")
            totals.update(step["calls"])
            if lead in checkpoints:
                kept[lead] = (z, b)
                samples[str(lead)] = {"issue_time_s": float(issue_time), "target_time_s": float(issue_time + lead * dt),
                                      "observed_clock_ctu": step["clock_values"].tolist(),
                                      "z_rms": float(z.float().square().mean().sqrt().item()),
                                      "b": b[0].tolist()}
            if lead < horizon:
                expected_z = torch.cat((expected_z[:, 1:], z[:, None]), dim=1)
                expected_b = torch.cat((expected_b[:, 1:], b[:, None]), dim=1)
    _require(hook_state() == baseline_hooks, "hook handles remain after rollout")
    return {
        "member_seed": seed, "horizon": horizon, "calls": dict(totals),
        "observed_initial_history_matched": True, "predicted_z_b_fifo_transitions_matched": horizon - 1,
        "clean_tokens_per_frame": tokens, "condition_slots_per_frame": 5, "slot_width": 256,
        "clean_model_width": width, "history_kv_tokens": 4 * tokens, "selected_leads": samples,
        "original_hooks_restored": True,
    }, kept
