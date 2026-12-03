"""SA-PEF (arXiv:2601.20738v1) with this project's sample-weighted FL.

r=-e in the paper: z=x+alpha*r; u=LocalTrain(z)-z;
v=u+(1-alpha)*r; s=C(v); r'=v-s. Inactive buffers are unchanged.
This is a known-method adaptation, not a new algorithm or theory transfer.
"""
import math
import torch
from sparsification.error_feedback import StableErrorFeedback
from utils.numerical_guard import check_finite


def validate_sa_pef(policy, method, decay, clip, public_coordinates, use_pqc, pack_schedule, defa_policy=None):
    if policy is None:
        return None
    if defa_policy is not None:
        raise ValueError('sa_pef and defa_fl are mutually exclusive')
    if not isinstance(policy, dict) or set(policy) != {'alpha', 'output'}:
        raise ValueError('sa_pef requires exactly alpha and output')
    alpha = policy['alpha']
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError('SA-PEF alpha must be a real number in [0,1]')
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0. <= alpha <= 1.:
        raise ValueError('SA-PEF alpha must be finite and in [0,1]')
    if policy['output'] != 'server_model':
        raise ValueError('SA-PEF outputs the server model without final residual correction')
    if method != 'balanced_ef' or decay != 1.-alpha or clip is not None:
        raise ValueError('SA-PEF requires balanced_ef, decay=1-alpha, clip=None')
    if public_coordinates is None or use_pqc or pack_schedule:
        raise ValueError('SA-PEF currently requires fixed public support without PQC or pack schedules')
    return alpha


class PartialErrorFeedback(StableErrorFeedback):
    """Fixed partial carry; keep the old full-EF defect as a separate diagnostic.

    alpha=0 delegates to the legacy kernel for exact baseline compatibility,
    including its <=1e-12 residual-norm shortcut. Positive alpha uses the
    explicit partial-carry formula even below that threshold; no clipping.
    """
    def __init__(self, alpha):
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0. <= alpha <= 1.:
            raise ValueError('alpha must be finite and in [0,1]')
        self.alpha = float(alpha)
        super().__init__(decay=1.-self.alpha, clip_factor=None)

    def compensate(self, client_id, raw_update, mode='fixed', **kwargs):
        if mode != 'fixed':
            raise ValueError('SA-PEF forbids adaptive residual feedback')
        raw = raw_update.detach().cpu().float()
        prior = self._get_residual(client_id, raw)
        rnd = kwargs.get('round_idx', 0)
        check_finite(rnd, 'sa_pef_compression_input', [('raw', raw), ('prior_residual', prior)])
        working = super().compensate(client_id, raw, mode=mode, **kwargs)
        if self.alpha > 0.:
            working = raw + self.decay * prior
            self._last_stats[client_id].update(gamma=self.decay, gamma_min=self.decay,
                                               gamma_max=self.decay, gamma_std=0.)
        check_finite(rnd, 'sa_pef_compression_input', [('working', working)])
        return working

    def update(self, client_id, raw_update, compensated_update, sparse_update):
        prior = self._get_residual(client_id, raw_update).clone()
        residual = super().update(client_id, raw_update, compensated_update, sparse_update)
        # Full-EF defect remains in ef_balance_defect_l2 and need not be zero.
        defect = raw_update.detach().cpu().float() + self.decay*prior - sparse_update.detach().cpu().float() - residual
        self._last_stats[client_id]['sa_pef_balance_defect_l2'] = float(torch.linalg.vector_norm(defect))
        return residual
