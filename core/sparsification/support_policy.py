"""Explicit fixed-budget support controls for research, not a privacy protocol."""
from typing import Sequence
import numpy as np
import torch

from .layer_aware import select_balanced_layer_aware_packs_by_count
from .pack_topk import pack_l2_scores, split_pack_ranges


def parameter_packs(layer_ranges, pack_size: int, names: Sequence[str]):
    known = {name for name, _, _ in layer_ranges}
    if set(names) - known:
        raise ValueError(f"Unknown protected parameters: {sorted(set(names) - known)}")
    return sorted({p for name, start, end in layer_ranges if name in names
                   for p in range(start // pack_size, (end - 1) // pack_size + 1)})


def select_support(vector, layer_ranges, pack_size, budget, policy, round_index):
    """Reserve within q, then retain the strongest legacy proposals that fit.

    The common schedule uses public topology, seed, and round only. Its full
    coverage guarantee is across global rounds, not each partial client's
    participation sequence. Selected slots are not proven honest contributions.
    """
    m = len(split_pack_ranges(vector.numel(), pack_size))
    if not isinstance(budget, int) or not 1 <= budget <= m:
        raise ValueError("budget must be an integer in [1, total packs]")
    strategy = policy.get("strategy", "legacy")
    if strategy not in {"legacy", "head_reserved", "random_reserved", "common_rotating", "common_random"}:
        raise ValueError(f"Unknown support strategy: {strategy}")
    if strategy == "legacy":
        return select_balanced_layer_aware_packs_by_count(vector, layer_ranges, pack_size, budget)
    protected = parameter_packs(layer_ranges, pack_size, policy.get("protected_parameters", []))
    if not protected:
        raise ValueError("A nonempty protected parameter list is required")
    if len(protected) > budget:
        raise ValueError("Required packs exceed the fixed budget")
    remaining = [p for p in range(m) if p not in protected]
    local_rng = np.random.default_rng(int(policy.get("schedule_seed", 1601)))
    if strategy == "random_reserved":
        if len(remaining) < len(protected):
            raise ValueError("Not enough non-head packs for the matched control")
        required = sorted(local_rng.choice(remaining, len(protected), replace=False).tolist())
    else:
        required = protected
    if strategy in {"common_rotating", "common_random"}:
        free = budget - len(required)
        if free == 0 and remaining:
            raise ValueError("Common support policy needs room outside protected packs")
        if round_index < 1:
            raise ValueError("round_index must be positive")
        if strategy == "common_random":
            # A separate stream for each public round: independent of private
            # updates, client order, call history, and all ambient training RNG.
            rng = np.random.default_rng(np.random.SeedSequence([
                int(policy.get("schedule_seed", 1601)), int(round_index)]))
            return sorted(required + rng.choice(remaining, free, replace=False).tolist())
        order = local_rng.permutation(remaining).tolist()
        start = (round_index - 1) * free
        return sorted(required + [order[(start + j) % len(order)] for j in range(free)])
    proposals = select_balanced_layer_aware_packs_by_count(vector, layer_ranges, pack_size, budget)
    scores = pack_l2_scores(vector, pack_size)
    optional = sorted((p for p in proposals if p not in required),
                      key=lambda p: (-float(scores[p]), p))
    selected = sorted(required + optional[:budget - len(required)])
    assert len(selected) == budget and len(set(selected)) == budget
    return selected


def parameter_coverage(selected, layer_ranges, pack_size):
    """Actual coordinate coverage; never assign cross-layer packs by majority."""
    return {name: sum(max(0, min(end, (p + 1) * pack_size) - max(start, p * pack_size))
                      for p in set(selected)) / (end - start)
            for name, start, end in layer_ranges}


def round_support_diagnostics(selected_sets, client_ids, layer_ranges, pack_size, buffers, policy):
    import json
    coverages = [parameter_coverage(s, layer_ranges, pack_size) for s in selected_sets]
    protected = policy.get("protected_parameters", [])
    residuals = {name: float(np.mean([
        float(torch.linalg.vector_norm(buffers[cid][start:end])) if cid in buffers else 0.
        for cid in client_ids])) for name, start, end in layer_ranges}
    dump = lambda obj: json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "support_strategy": policy.get("strategy", "legacy"),
        "selected_packs_by_client_json": dump(dict(zip(map(str, client_ids), selected_sets))),
        "mean_parameter_coverage_json": dump({name: float(np.mean([c[name] for c in coverages])) for name, _, _ in layer_ranges}),
        "zero_coverage_client_fraction_json": dump({name: float(np.mean([c[name] == 0 for c in coverages])) for name, _, _ in layer_ranges}),
        "mean_parameter_residual_l2_json": dump(residuals),
        "head_complete_client_fraction": float(np.mean([all(c[name] == 1 for name in protected) for c in coverages])) if protected else float("nan"),
    }
