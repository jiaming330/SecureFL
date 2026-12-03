from typing import Dict
import math
import torch


class ResidualAwareBudgetController:
    """P2-v1 continuous residual-aware keep-ratio controller.

    Kept for reproducibility of the earlier P2 experiments.
    """

    def __init__(
        self,
        base_ratio: float = 0.10,
        min_ratio: float = 0.05,
        max_ratio: float = 0.15,
        target_pressure: float = 2.50,
        ema: float = 0.30,
        warmup_rounds: int = 3,
        eps: float = 1e-12,
    ):
        if not (0.0 < min_ratio <= base_ratio <= max_ratio <= 1.0):
            raise ValueError("Require 0 < min_ratio <= base_ratio <= max_ratio <= 1")
        if target_pressure <= 0:
            raise ValueError("target_pressure must be > 0")
        if not (0.0 <= ema < 1.0):
            raise ValueError("ema must be in [0, 1)")
        if warmup_rounds < 0:
            raise ValueError("warmup_rounds must be >= 0")

        self.base_ratio = float(base_ratio)
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.target_pressure = float(target_pressure)
        self.ema = float(ema)
        self.warmup_rounds = int(warmup_rounds)
        self.eps = float(eps)
        self._ratio_state: Dict[int, float] = {}

    def choose_ratio(
        self,
        client_id: int,
        raw_update: torch.Tensor,
        residual_norm: float,
        round_idx: int,
        total_packs: int,
    ) -> Dict[str, float]:
        raw = raw_update.detach().cpu().float()
        raw_norm = float(torch.linalg.vector_norm(raw, ord=2).item())
        pressure = float(residual_norm) / max(raw_norm, self.eps)

        previous = float(self._ratio_state.get(client_id, self.base_ratio))
        if int(round_idx) <= self.warmup_rounds or float(residual_norm) <= self.eps:
            target_ratio = self.base_ratio
            smoothed_ratio = self.base_ratio
        else:
            normalized_pressure = pressure / (pressure + self.target_pressure)
            target_ratio = self.min_ratio + (self.max_ratio - self.min_ratio) * normalized_pressure
            target_ratio = min(self.max_ratio, max(self.min_ratio, target_ratio))
            smoothed_ratio = self.ema * previous + (1.0 - self.ema) * target_ratio
            smoothed_ratio = min(self.max_ratio, max(self.min_ratio, smoothed_ratio))

        self._ratio_state[client_id] = smoothed_ratio
        m = max(1, int(total_packs))
        selected_packs = max(1, min(m, int(math.ceil(m * smoothed_ratio))))
        actual_ratio = selected_packs / m

        return {
            "residual_pressure": pressure,
            "raw_update_norm": raw_norm,
            "residual_norm_before": float(residual_norm),
            "target_keep_ratio": float(target_ratio),
            "smoothed_keep_ratio": float(smoothed_ratio),
            "actual_keep_ratio": float(actual_ratio),
            "selected_packs_budget": float(selected_packs),
        }


class ResidualAwareIntegerPackController:
    """P2-v2.2 residual-aware integer CKKS pack budget controller.

    P2-v2.2 keeps the cold-start-safe EMA from P2-v2.1, but changes the role
    of the 7-pack state.  The maximum budget is no longer a generic response
    to any high residual pressure.  It is a *debt-repayment* state that can be
    entered only after the client has first been compressed below the base
    budget.

    This implements a conservative state machine:

      * base -> min: persistent low raw + smoothed pressure (slow decrease);
      * min -> base: moderate pressure recovery (fast recovery);
      * min -> max: severe residual spike after compression (debt repayment);
      * max -> base: release repayment once both raw and smoothed pressure are
        safely below ``up_exit``;
      * base never jumps directly to max.

    Residual pressure for client i at round t is

        rho_i^t = ||r_i^{t-1}||_2 / (||g_i^t||_2 + eps)

    where r is the error-feedback residual and g is the current local update.
    """

    def __init__(
        self,
        base_packs: int = 6,
        min_packs: int = 5,
        max_packs: int = 7,
        down_enter: float = 1.15,
        down_exit: float = 1.20,
        up_enter: float = 1.50,
        up_exit: float = 1.30,
        pressure_ema: float = 0.50,
        down_patience: int = 2,
        warmup_rounds: int = 3,
        eps: float = 1e-12,
    ):
        if not (1 <= int(min_packs) <= int(base_packs) <= int(max_packs)):
            raise ValueError("Require 1 <= min_packs <= base_packs <= max_packs")
        if not (0.0 < down_enter < down_exit < up_enter):
            raise ValueError("Require 0 < down_enter < down_exit < up_enter")
        if not (down_exit < up_enter and down_enter < up_exit < up_enter):
            raise ValueError("up_exit must lie between down_enter and up_enter")
        if not (0.0 <= pressure_ema < 1.0):
            raise ValueError("pressure_ema must be in [0, 1)")
        if int(down_patience) < 1:
            raise ValueError("down_patience must be >= 1")
        if int(warmup_rounds) < 0:
            raise ValueError("warmup_rounds must be >= 0")

        self.base_packs = int(base_packs)
        self.min_packs = int(min_packs)
        self.max_packs = int(max_packs)
        self.down_enter = float(down_enter)
        self.down_exit = float(down_exit)
        self.up_enter = float(up_enter)
        self.up_exit = float(up_exit)
        self.pressure_ema = float(pressure_ema)
        self.down_patience = int(down_patience)
        self.warmup_rounds = int(warmup_rounds)
        self.eps = float(eps)

        self._pack_state: Dict[int, int] = {}
        self._pressure_state: Dict[int, float] = {}
        self._low_streak: Dict[int, int] = {}

    def _update_pressure_ema(self, client_id: int, pressure: float) -> float:
        """Cold-start-safe EMA: first meaningful sample initializes state."""
        previous = self._pressure_state.get(client_id)
        if previous is None:
            smoothed = float(pressure)
        else:
            smoothed = (
                self.pressure_ema * float(previous)
                + (1.0 - self.pressure_ema) * float(pressure)
            )
        self._pressure_state[client_id] = float(smoothed)
        return float(smoothed)

    def choose_packs(
        self,
        client_id: int,
        raw_update: torch.Tensor,
        residual_norm: float,
        round_idx: int,
        total_packs: int,
    ) -> Dict[str, float]:
        m = max(1, int(total_packs))
        min_packs = min(m, self.min_packs)
        base_packs = min(m, max(min_packs, self.base_packs))
        max_packs = min(m, max(base_packs, self.max_packs))

        raw = raw_update.detach().cpu().float()
        raw_norm = float(torch.linalg.vector_norm(raw, ord=2).item())
        pressure = float(residual_norm) / max(raw_norm, self.eps)

        current = int(self._pack_state.get(client_id, base_packs))
        current = min(max_packs, max(min_packs, current))
        low_streak = int(self._low_streak.get(client_id, 0))
        action = "hold"

        meaningful_pressure = (
            int(round_idx) > self.warmup_rounds
            and float(residual_norm) > self.eps
        )

        if not meaningful_pressure:
            smoothed_pressure = float(pressure)
            current = base_packs
            low_streak = 0
            action = "warmup/base"
        else:
            smoothed_pressure = self._update_pressure_ema(client_id, pressure)

            if current < base_packs:
                # DEBT-AWARE FAST REPAYMENT: the expensive 7-pack state is
                # available only after compression has already saved traffic.
                # A severe raw residual spike then repays that compression debt.
                if pressure >= self.up_enter and max_packs > base_packs:
                    current = max_packs
                    low_streak = 0
                    action = "repay-debt->max"
                elif pressure >= self.down_exit or smoothed_pressure >= self.down_exit:
                    current = base_packs
                    low_streak = 0
                    action = "recover-compressed->base"
                else:
                    action = "hold-low"

            elif current > base_packs:
                # Repayment is temporary.  Return to the ordinary 6-pack base
                # only after both signals have clearly left the high region.
                if pressure <= self.up_exit and smoothed_pressure <= self.up_exit:
                    current = base_packs
                    action = "release-repayment->base"
                else:
                    action = "hold-repayment"
                low_streak = 0

            else:
                # IMPORTANT P2-v2.2 CHANGE: base never jumps directly to max.
                # Fixed-6 already supplies the reference accuracy, so spending
                # a seventh pack is justified only as repayment for a prior
                # compression episode.
                low_now = (
                    pressure <= self.down_enter
                    and smoothed_pressure <= self.down_enter
                )
                if low_now and current > min_packs:
                    low_streak += 1
                    if low_streak >= self.down_patience:
                        current -= 1
                        low_streak = 0
                        action = "compress-confirmed-1"
                    else:
                        action = "low-confirm"
                else:
                    low_streak = 0
                    if pressure >= self.up_enter:
                        action = "hold-base/high-no-extra"
                    else:
                        action = "hold-base"

        current = min(max_packs, max(min_packs, int(current)))
        self._pack_state[client_id] = current
        self._low_streak[client_id] = low_streak

        return {
            "residual_pressure": float(pressure),
            "smoothed_residual_pressure": float(smoothed_pressure),
            "raw_update_norm": float(raw_norm),
            "residual_norm_before": float(residual_norm),
            "selected_packs_budget": float(current),
            "actual_keep_ratio": float(current / m),
            "base_packs": float(base_packs),
            "min_packs": float(min_packs),
            "max_packs": float(max_packs),
            "low_streak": float(low_streak),
            "action": action,
        }
