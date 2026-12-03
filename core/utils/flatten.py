from collections import OrderedDict
from typing import Dict, List, Tuple
import torch


def clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> OrderedDict:
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in state_dict.items())


def state_dict_to_vector(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.detach().cpu().reshape(-1).float() for v in state_dict.values()])


def vector_to_state_dict(vector: torch.Tensor, reference_state: Dict[str, torch.Tensor]) -> OrderedDict:
    vector = vector.detach().cpu().float()
    out = OrderedDict()
    offset = 0
    for key, ref in reference_state.items():
        numel = ref.numel()
        values = vector[offset:offset + numel].reshape(ref.shape)
        # BatchNorm counters and other integral buffers travel through the
        # flattened aggregation vector. CKKS reconstruction noise immediately
        # below an integer must not truncate the counter by one on cast.
        if not (ref.dtype.is_floating_point or ref.dtype.is_complex):
            values = values.round()
        out[key] = values.to(dtype=ref.dtype).clone()
        offset += numel
    if offset != vector.numel():
        raise ValueError("Vector length does not match reference state_dict.")
    return out


def layer_slices(reference_state: Dict[str, torch.Tensor]) -> List[Tuple[str, int, int]]:
    slices = []
    offset = 0
    for key, tensor in reference_state.items():
        end = offset + tensor.numel()
        slices.append((key, offset, end))
        offset = end
    return slices


def state_delta(local_state: Dict[str, torch.Tensor], global_state: Dict[str, torch.Tensor]) -> OrderedDict:
    return OrderedDict((k, local_state[k].detach().cpu() - global_state[k].detach().cpu()) for k in global_state.keys())


def add_vector_delta_to_state(global_state: Dict[str, torch.Tensor], delta_vec: torch.Tensor) -> OrderedDict:
    delta_state = vector_to_state_dict(delta_vec, global_state)
    return OrderedDict((k, global_state[k].detach().cpu() + delta_state[k].detach().cpu()) for k in global_state.keys())


def weighted_average_vectors(vectors, weights) -> torch.Tensor:
    if not vectors:
        raise ValueError("No vectors to aggregate.")
    out = torch.zeros_like(vectors[0].detach().cpu().float())
    for vec, w in zip(vectors, weights):
        out += vec.detach().cpu().float() * float(w)
    return out
