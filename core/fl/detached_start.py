"""DEF-A-inspired FL adaptation: local start shift with full additive EF.

This is an adaptation of Xu & Huang (ICML 2022), Algorithm 1, not a new
algorithm or a claim that its synchronous-SGD guarantees extend to local FL.
The FL client returns its delta relative to the shifted start it receives.
"""
import math
import torch
from utils.flatten import add_vector_delta_to_state


def validate_defa(policy, method, decay, clip, public_coordinates, use_pqc, pack_schedule):
    if policy is None:
        return None
    if not isinstance(policy, dict) or set(policy) != {'lambda', 'output'}:
        raise ValueError('defa_fl requires exactly lambda and output')
    coefficient = policy['lambda']
    if isinstance(coefficient, bool) or not isinstance(coefficient, (int, float)):
        raise ValueError('DEF-A FL lambda must be a real number in [0,1]')
    coefficient = float(coefficient)
    if not math.isfinite(coefficient) or not 0. <= coefficient <= 1.:
        raise ValueError('DEF-A FL lambda must be finite and in [0,1]')
    if policy['output'] != 'server_model':
        raise ValueError('Only DEF-A server model is implemented; no uncharged final residual correction')
    if method != 'balanced_ef' or decay != 1. or clip is not None:
        raise ValueError('DEF-A FL requires fixed, full EF: balanced_ef, decay=1, clip=None')
    if public_coordinates is None or use_pqc or pack_schedule:
        raise ValueError('DEF-A FL currently requires fixed public support without PQC or pack schedules')
    return coefficient


def shifted_local_start(global_state, residual, coefficient):
    """Return a detached start, never alter the server state or stored residual.

    coefficient=0 or a client's first participation takes the exact old path.
    No shifted-start increment is added to the client's eventual local delta.
    """
    if coefficient == 0. or residual is None:
        return global_state, 0.
    shift = residual.detach().cpu().float() * coefficient
    start = add_vector_delta_to_state(global_state, shift)
    return start, float(torch.linalg.vector_norm(shift.double()))
