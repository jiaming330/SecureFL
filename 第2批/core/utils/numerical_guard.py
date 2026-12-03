"""Explicit experiment failure without replacing invalid updates by zeros."""
import math
import torch


class NumericalFailure(RuntimeError):
    def __init__(self, round_index, stage, details):
        self.round_index, self.stage, self.details = int(round_index), stage, details
        super().__init__(f"Nonfinite training state at round {round_index}, stage {stage}: {details}")


def check_finite(round_index, stage, tensors=(), scalars=()):
    invalid = {}
    for name, tensor in tensors:
        count = int((~torch.isfinite(tensor)).sum())
        if count:
            invalid[name] = {"nonfinite_elements": count, "total_elements": tensor.numel()}
    for name, value in scalars:
        if not math.isfinite(float(value)):
            invalid[name] = str(float(value))
    if invalid:
        raise NumericalFailure(round_index, stage, invalid)
