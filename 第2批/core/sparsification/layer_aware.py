from typing import List, Sequence, Tuple
import math
import torch

from .pack_topk import split_pack_ranges, pack_l2_scores


def _dominant_layer_for_pack(pack_start: int, pack_end: int, layer_ranges: Sequence[Tuple[str, int, int]]) -> int:
    best_layer = 0
    best_overlap = -1
    for idx, (_, layer_start, layer_end) in enumerate(layer_ranges):
        overlap = max(0, min(pack_end, layer_end) - max(pack_start, layer_start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_layer = idx
    return best_layer


def select_balanced_layer_aware_packs_by_count(
    vector: torch.Tensor,
    layer_ranges: Sequence[Tuple[str, int, int]],
    pack_size: int,
    num_selected_packs: int,
) -> List[int]:
    """Balanced Layer-aware Pack Selection with an explicit integer budget.

    P2-v2 uses this function so the communication controller directly chooses
    the number of CKKS ciphertext packs rather than relying on keep-ratio
    rounding.
    """
    ranges = split_pack_ranges(vector.numel(), pack_size)
    m = len(ranges)
    if m <= 0:
        return []
    q = max(1, min(m, int(num_selected_packs)))
    scores = pack_l2_scores(vector, pack_size)

    layer_to_packs = {layer_idx: [] for layer_idx in range(len(layer_ranges))}
    for pack_idx, (start, end) in enumerate(ranges):
        layer_idx = _dominant_layer_for_pack(start, end, layer_ranges)
        layer_to_packs[layer_idx].append(pack_idx)

    layer_importance = []
    for layer_idx in range(len(layer_ranges)):
        packs = layer_to_packs[layer_idx]
        value = float(scores[packs].sum().item()) if packs else 0.0
        layer_importance.append(value)
    total_importance = sum(layer_importance)

    selected = []
    for layer_idx, packs in layer_to_packs.items():
        if not packs:
            continue
        if total_importance <= 0:
            layer_budget = max(1, int(math.ceil(q / max(len(layer_to_packs), 1))))
        else:
            layer_budget = max(1, int(math.ceil(q * layer_importance[layer_idx] / total_importance)))
        layer_budget = min(layer_budget, len(packs))
        pack_scores = [(p, float(scores[p].item())) for p in packs]
        pack_scores.sort(key=lambda x: x[1], reverse=True)
        selected.extend([p for p, _ in pack_scores[:layer_budget]])

    selected = sorted(set(selected))
    if len(selected) > q:
        selected.sort(key=lambda p: float(scores[p].item()), reverse=True)
        selected = selected[:q]
    elif len(selected) < q:
        remaining = [p for p in range(m) if p not in selected]
        remaining.sort(key=lambda p: float(scores[p].item()), reverse=True)
        selected.extend(remaining[: q - len(selected)])

    selected = sorted(set(selected))
    return selected[:q]


def select_balanced_layer_aware_packs(
    vector: torch.Tensor,
    layer_ranges: Sequence[Tuple[str, int, int]],
    pack_size: int,
    keep_ratio: float,
) -> List[int]:
    """Balanced Layer-aware Pack Selection using a keep-ratio interface."""
    m = len(split_pack_ranges(vector.numel(), pack_size))
    q = max(1, int(math.ceil(m * keep_ratio)))
    return select_balanced_layer_aware_packs_by_count(
        vector=vector,
        layer_ranges=layer_ranges,
        pack_size=pack_size,
        num_selected_packs=q,
    )
