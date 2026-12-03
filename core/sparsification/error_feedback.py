from typing import Dict, Optional, Tuple
import torch


class StableErrorFeedback:
    """Residual compensation for sparse FL updates.

    Supports fixed residual decay, direction-aware adaptive residual decay,
    and pack-wise adaptive residual decay.

    Pack-wise modes are designed for pack-level sparsification: each CKKS pack
    can use its own residual replay coefficient gamma_k according to the cosine
    similarity between the current local update pack and the historical residual
    pack. This does not change the number of uploaded packs, so it does not
    increase communication cost.
    """
    def __init__(self, decay: float = 0.5, clip_factor: Optional[float] = 1.0, eps: float = 1e-12, tau: float = 1.0):
        self.decay = float(decay)
        # None explicitly disables residual clipping. With decay=1 and fixed
        # mode this is the standard EF recurrence, not the historical heuristic.
        self.clip_factor = None if clip_factor is None else float(clip_factor)
        if self.clip_factor is not None and self.clip_factor < 0:
            raise ValueError("clip_factor must be nonnegative or None")
        self.eps = float(eps)
        self.tau = float(tau)
        self._buffers: Dict[int, torch.Tensor] = {}
        self._last_stats: Dict[int, Dict[str, float]] = {}

    def _get_residual(self, client_id: int, like: torch.Tensor) -> torch.Tensor:
        residual = self._buffers.get(client_id)
        if residual is None:
            residual = torch.zeros_like(like.detach().cpu().float())
        return residual.detach().cpu().float()

    def _cosine(self, a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> float:
        if a is None or b is None:
            return 0.0
        a = a.detach().cpu().float().reshape(-1)
        b = b.detach().cpu().float().reshape(-1)
        if a.numel() != b.numel():
            return 0.0
        an = torch.linalg.vector_norm(a, ord=2)
        bn = torch.linalg.vector_norm(b, ord=2)
        denom = float((an * bn + self.eps).item())
        if denom <= self.eps:
            return 0.0
        return float((torch.dot(a, b) / denom).item())

    def _magnitude_gate(self, raw_update: torch.Tensor, residual: torch.Tensor) -> float:
        raw = raw_update.detach().cpu().float()
        res = residual.detach().cpu().float()
        raw_norm = torch.linalg.vector_norm(raw, ord=2)
        residual_norm = torch.linalg.vector_norm(res, ord=2)
        return min(1.0, float((self.tau * raw_norm / (residual_norm + self.eps)).item()))

    def _pack_ranges(self, n: int, pack_size: int):
        for start in range(0, n, pack_size):
            yield start, min(start + pack_size, n)

    def _pack_cosine_and_gamma(
        self,
        raw: torch.Tensor,
        residual: torch.Tensor,
        pack_size: int,
        mode: str,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return vector gamma for each coordinate, constant inside each pack."""
        raw = raw.detach().cpu().float().reshape(-1)
        residual = residual.detach().cpu().float().reshape(-1)
        gamma_vec = torch.empty_like(raw)

        raw_global_norm = torch.linalg.vector_norm(raw, ord=2)
        res_global_norm = torch.linalg.vector_norm(residual, ord=2)
        # Very small threshold avoids using unstable cosine on near-zero packs.
        min_raw = float((0.001 * raw_global_norm / max(1, (raw.numel() + pack_size - 1) // pack_size)).item())
        min_res = float((0.001 * res_global_norm / max(1, (residual.numel() + pack_size - 1) // pack_size)).item())

        gammas, scores, raw_cosines, res_ratios = [], [], [], []
        active = 0
        for start, end in self._pack_ranges(raw.numel(), pack_size):
            gk = raw[start:end]
            rk = residual[start:end]
            gn = torch.linalg.vector_norm(gk, ord=2)
            rn = torch.linalg.vector_norm(rk, ord=2)

            if float(gn.item()) <= max(self.eps, min_raw) or float(rn.item()) <= max(self.eps, min_res):
                cos_raw = 0.0
                score = 0.0
                ratio = 0.0
            else:
                cos_raw = self._cosine(gk, rk)
                score = max(0.0, cos_raw)
                # residual/current relative magnitude gate per pack; capped to avoid boosting tiny noisy packs.
                ratio = min(1.0, float((rn / (gn + self.eps)).item()))
                active += 1

            if mode == "packwise_softboost_08_09":
                gamma = 0.8 + 0.10 * score
            elif mode == "packwise_softboost_08_095":
                gamma = 0.8 + 0.15 * score
            elif mode == "packwise_softboost_08_0925":
                gamma = 0.8 + 0.125 * score
            elif mode == "packwise_softboost_085_095":
                gamma = 0.85 + 0.10 * score
            elif mode == "packwise_magboost_08_09":
                # Boost only when the aligned residual also has meaningful magnitude.
                gamma = 0.8 + 0.10 * score * ratio
            elif mode == "packwise_veto_softboost_08_09":
                # Default 0.8; lightly reduce only for clearly opposite directions; boost if aligned.
                if cos_raw < -0.25:
                    gamma = 0.7
                else:
                    gamma = 0.8 + 0.10 * score
            elif mode == "packwise_selective_boost_08_09":
                # Only highly aligned packs get a boost; otherwise keep fixed08.
                gamma = 0.8 + 0.10 * max(0.0, (score - 0.5) / 0.5)
            else:
                raise ValueError(f"Unsupported pack-wise mode: {mode}")

            gamma = min(1.0, max(0.0, float(gamma)))
            gamma_vec[start:end] = gamma
            gammas.append(gamma)
            scores.append(score)
            raw_cosines.append(cos_raw)
            res_ratios.append(ratio)

        gamma_t = torch.tensor(gammas, dtype=torch.float32) if gammas else torch.tensor([0.0])
        score_t = torch.tensor(scores, dtype=torch.float32) if scores else torch.tensor([0.0])
        cos_t = torch.tensor(raw_cosines, dtype=torch.float32) if raw_cosines else torch.tensor([0.0])
        ratio_t = torch.tensor(res_ratios, dtype=torch.float32) if res_ratios else torch.tensor([0.0])
        stats = {
            "gamma": float(gamma_t.mean().item()),
            "gamma_min": float(gamma_t.min().item()),
            "gamma_max": float(gamma_t.max().item()),
            "gamma_std": float(gamma_t.std(unbiased=False).item()),
            "local_score": float(score_t.mean().item()),
            "local_cos_raw": float(cos_t.mean().item()),
            "pack_residual_ratio": float(ratio_t.mean().item()),
            "pack_active_ratio": float(active / max(1, len(gammas))),
        }
        return gamma_vec, stats

    def compensate(
        self,
        client_id: int,
        raw_update: torch.Tensor,
        mode: str = "fixed",
        previous_global_update: Optional[torch.Tensor] = None,
        global_stability: float = 0.0,
        pack_size: Optional[int] = None,
        round_idx: int = 0,
    ) -> torch.Tensor:
        """Return raw_update + gamma * residual.

        mode options:
        - fixed: use self.decay
        - localcos/globalcos/hybrid and anchored variants: vector-level gamma
        - packwise_*: per-pack gamma_k
        """
        raw = raw_update.detach().cpu().float()
        residual = self._get_residual(client_id, raw)
        residual_norm = float(torch.linalg.vector_norm(residual, ord=2).item())

        local_cos_raw = self._cosine(raw, residual)
        local_score = max(0.0, local_cos_raw)
        global_score = max(0.0, self._cosine(previous_global_update, residual))
        beta = min(1.0, max(0.0, float(global_stability)))
        magnitude_gate = self._magnitude_gate(raw, residual)

        packwise_modes = {
            "packwise_softboost_08_09",
            "packwise_softboost_08_095",
            "packwise_softboost_08_0925",
            "packwise_softboost_085_095",
            "late_packwise_softboost_08_095",
            "packwise_magboost_08_09",
            "packwise_veto_softboost_08_09",
            "packwise_selective_boost_08_09",
        }

        if residual_norm <= self.eps:
            gamma = 0.0
            direction_score = 0.0
            self._last_stats[client_id] = {
                "gamma": 0.0,
                "local_score": 0.0,
                "local_cos_raw": 0.0,
                "global_score": 0.0,
                "global_stability": beta,
                "magnitude_gate": magnitude_gate,
                "residual_norm_before": residual_norm,
                "gamma_min": 0.0,
                "gamma_max": 0.0,
                "gamma_std": 0.0,
                "pack_residual_ratio": 0.0,
                "pack_active_ratio": 0.0,
            }
            return raw

        if mode in packwise_modes:
            if pack_size is None or int(pack_size) <= 0:
                raise ValueError("packwise adaptive EF requires a valid pack_size")
            effective_mode = mode
            if mode == "late_packwise_softboost_08_095":
                # Warm-up stage: keep the strong and stable fixed08 baseline;
                # after round 10, enable pack-wise softboost.
                if int(round_idx) <= 10:
                    gamma_vec = torch.full_like(raw.reshape(-1), 0.8)
                    pack_stats = {
                        "gamma": 0.8, "gamma_min": 0.8, "gamma_max": 0.8, "gamma_std": 0.0,
                        "local_score": 0.0, "local_cos_raw": 0.0,
                        "pack_residual_ratio": 0.0, "pack_active_ratio": 0.0,
                    }
                    self._last_stats[client_id] = {
                        **pack_stats,
                        "global_score": global_score,
                        "global_stability": beta,
                        "magnitude_gate": 1.0,
                        "residual_norm_before": residual_norm,
                    }
                    return raw + gamma_vec.reshape_as(raw) * residual
                effective_mode = "packwise_softboost_08_095"
            gamma_vec, pack_stats = self._pack_cosine_and_gamma(raw, residual, int(pack_size), effective_mode)
            self._last_stats[client_id] = {
                **pack_stats,
                "global_score": global_score,
                "global_stability": beta,
                "magnitude_gate": 1.0,
                "residual_norm_before": residual_norm,
            }
            return raw + gamma_vec.reshape_as(raw) * residual

        if mode == "fixed":
            gamma = min(1.0, max(0.0, self.decay))
            direction_score = gamma
        elif mode == "localcos":
            direction_score = local_score
            gamma = direction_score * magnitude_gate
        elif mode == "globalcos":
            direction_score = global_score
            gamma = direction_score * magnitude_gate
        elif mode == "hybrid":
            direction_score = (1.0 - beta) * local_score + beta * global_score
            gamma = direction_score * magnitude_gate
        elif mode == "anchored_local_05_10":
            direction_score = local_score
            gamma = (0.5 + 0.5 * direction_score) * magnitude_gate
        elif mode == "anchored_local_06_10":
            direction_score = local_score
            gamma = (0.6 + 0.4 * direction_score) * magnitude_gate
        elif mode == "calibrated_local08":
            direction_score = local_score
            gamma = min(1.0, max(0.5, 0.8 + 0.4 * (direction_score - 0.5))) * magnitude_gate
        elif mode == "anchored_lhybrid_06_10":
            light_beta = 0.25 * beta
            direction_score = (1.0 - light_beta) * local_score + light_beta * global_score
            gamma = (0.6 + 0.4 * direction_score) * magnitude_gate
        elif mode == "calibrated_lhybrid08":
            light_beta = 0.25 * beta
            direction_score = (1.0 - light_beta) * local_score + light_beta * global_score
            gamma = min(1.0, max(0.5, 0.8 + 0.4 * (direction_score - 0.5))) * magnitude_gate
        elif mode == "boost_local_08_10":
            threshold = 0.5
            direction_score = local_score
            boost = max(0.0, (direction_score - threshold) / (1.0 - threshold))
            gamma = min(1.0, 0.8 + 0.2 * boost)
        elif mode == "softboost_local_08_095":
            direction_score = local_score
            gamma = min(0.95, 0.8 + 0.15 * direction_score)
        elif mode == "veto_local_08_06":
            direction_score = local_score
            gamma = 0.6 if local_cos_raw < -0.2 else 0.8
        elif mode == "boost_veto_local_08_10":
            direction_score = local_score
            if local_cos_raw < -0.2:
                gamma = 0.6
            else:
                threshold = 0.5
                boost = max(0.0, (direction_score - threshold) / (1.0 - threshold))
                gamma = min(1.0, 0.8 + 0.2 * boost)
        else:
            raise ValueError(f"Unsupported error-feedback mode: {mode}")

        gamma = min(1.0, max(0.0, float(gamma)))
        self._last_stats[client_id] = {
            "gamma": gamma,
            "local_score": local_score,
            "local_cos_raw": local_cos_raw,
            "global_score": global_score,
            "global_stability": beta,
            "magnitude_gate": magnitude_gate,
            "residual_norm_before": residual_norm,
            "gamma_min": gamma,
            "gamma_max": gamma,
            "gamma_std": 0.0,
            "pack_residual_ratio": 0.0,
            "pack_active_ratio": 0.0,
        }
        return raw + gamma * residual

    def update(self, client_id: int, raw_update: torch.Tensor, compensated_update: torch.Tensor, sparse_update: torch.Tensor) -> torch.Tensor:
        prior_residual = self._get_residual(client_id, raw_update)
        preliminary = compensated_update.detach().cpu().float() - sparse_update.detach().cpu().float()
        raw_norm = torch.linalg.vector_norm(raw_update.detach().cpu().float(), ord=2)
        residual_norm = torch.linalg.vector_norm(preliminary, ord=2)
        scale = 1.0 if self.clip_factor is None else min(1.0, float((self.clip_factor * raw_norm / (residual_norm + self.eps)).item()))
        residual = preliminary * scale
        self._buffers[client_id] = residual
        if client_id in self._last_stats:
            self._last_stats[client_id]["residual_clip_scale"] = scale
            self._last_stats[client_id]["residual_norm_after"] = float(torch.linalg.vector_norm(residual.float(), ord=2).item())
            self._last_stats[client_id]["residual_clip_discarded_l2"] = float(torch.linalg.vector_norm(preliminary - residual).item())
            # Standard EF conserves raw + prior residual = sent + new residual.
            # This diagnostic quantifies how decay/clipping depart from that
            # identity. It is not a convergence or privacy guarantee.
            defect = raw_update.detach().cpu().float() + prior_residual - sparse_update.detach().cpu().float() - residual
            self._last_stats[client_id]["ef_balance_defect_l2"] = float(torch.linalg.vector_norm(defect).item())
        return residual

    def residual_norm(self, client_id: int) -> float:
        buf = self._buffers.get(client_id)
        if buf is None:
            return 0.0
        return float(torch.linalg.vector_norm(buf.float(), ord=2).item())

    def residual_copy(self, client_id: int) -> Optional[torch.Tensor]:
        """Read a client's persisted error without creating or mutating it."""
        buf = self._buffers.get(client_id)
        return None if buf is None else buf.detach().cpu().float().clone()

    def last_stats(self, client_id: int) -> Dict[str, float]:
        return dict(self._last_stats.get(client_id, {}))

    def state_dict(self) -> Dict[str, object]:
        """Return checkpointable error-feedback state."""
        return {
            "buffers": {
                int(client_id): buffer.detach().cpu().float().clone()
                for client_id, buffer in self._buffers.items()
            },
            "last_stats": {
                int(client_id): dict(stats)
                for client_id, stats in self._last_stats.items()
            },
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Restore residual buffers from a trusted local checkpoint."""
        buffers = state.get("buffers", {})
        last_stats = state.get("last_stats", {})
        self._buffers = {
            int(client_id): buffer.detach().cpu().float().clone()
            for client_id, buffer in buffers.items()
        }
        self._last_stats = {
            int(client_id): dict(stats)
            for client_id, stats in last_stats.items()
        }
