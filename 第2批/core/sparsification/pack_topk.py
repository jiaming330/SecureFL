from typing import Iterable, List, Sequence, Tuple
import math
import torch


def num_packs(vector_length: int, pack_size: int) -> int:
    return int(math.ceil(vector_length / pack_size))


def split_pack_ranges(vector_length: int, pack_size: int) -> List[Tuple[int, int]]:
    return [(i, min(i + pack_size, vector_length)) for i in range(0, vector_length, pack_size)]


def pack_l2_scores(vector: torch.Tensor, pack_size: int) -> torch.Tensor:
    scores = []
    for start, end in split_pack_ranges(vector.numel(), pack_size):
        scores.append(torch.linalg.vector_norm(vector[start:end].float(), ord=2))
    return torch.stack(scores) if scores else torch.empty(0)


def select_global_topk_packs(vector: torch.Tensor, pack_size: int, keep_ratio: float) -> List[int]:
    """Select pack indices with largest L2 norms."""
    m = num_packs(vector.numel(), pack_size)
    q = max(1, int(math.ceil(m * keep_ratio)))
    scores = pack_l2_scores(vector, pack_size)
    return torch.topk(scores, k=min(q, m)).indices.cpu().tolist()


def apply_pack_mask(vector: torch.Tensor, selected_pack_indices: Sequence[int], pack_size: int) -> torch.Tensor:
    out = torch.zeros_like(vector.detach().cpu().float())
    ranges = split_pack_ranges(vector.numel(), pack_size)
    for idx in selected_pack_indices:
        if 0 <= int(idx) < len(ranges):
            start, end = ranges[int(idx)]
            out[start:end] = vector.detach().cpu().float()[start:end]
    return out


def sparsification_error(original: torch.Tensor, sparse: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(original.float(), ord=2).item()
    if denom == 0:
        return 0.0
    return float(torch.linalg.vector_norm((original - sparse).float(), ord=2).item() / denom)
