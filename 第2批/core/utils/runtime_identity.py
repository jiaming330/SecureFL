"""Shared entry/core identity composition; settings owned by R48 reproducibility."""
from copy import deepcopy
import hashlib
import json
from . import reproducibility as core_policy

STRICT_POLICY = core_policy.POLICY

def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=True,sort_keys=True,
        separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()

def apply_policy(policy, *, device="cuda"):
    return core_policy.apply_policy(policy,device)

def validate_active_profile(expected):
    if not isinstance(expected,dict):
        raise ValueError("Expected execution profile must be a mapping")
    actual=core_policy.apply_policy(expected.get("policy"),str(expected.get("device","")))
    if canonical_sha256(actual)!=canonical_sha256(expected):
        raise RuntimeError("Active strict execution profile differs from checkpoint identity")

def _effective_scu3(
    config: dict, method: str, use_ckks: bool, use_pqc: bool, pqc_server_id: str,
    *, keep_ratio: float | None = None, rounds: int | None = None,
    residual_decay: float | None = None, residual_clip_factor: float | None = None,
    residual_tau: float | None = None,
) -> dict | None:
    if not (
        use_ckks and use_pqc
        and config.get("research_transport", {}).get("backend") == "scu3"
    ):
        return None
    sparse = config.get("sparsification", {})
    return {
        "config": {key: deepcopy(value) for key, value in config.items() if key != "logging"},
        "method": method,
        "keep_ratio": float(sparse.get("keep_ratio", 0.1) if keep_ratio is None else keep_ratio),
        "rounds": int(config["training"]["rounds"] if rounds is None else rounds),
        "residual_decay": float(sparse.get("residual_decay", 0.5) if residual_decay is None else residual_decay),
        "residual_clip_factor": (
            None if (sparse.get("residual_clip_factor", 1.0) if residual_clip_factor is None else residual_clip_factor) is None
            else float(sparse.get("residual_clip_factor", 1.0) if residual_clip_factor is None else residual_clip_factor)
        ),
        "residual_tau": float(sparse.get("residual_tau", 1.0) if residual_tau is None else residual_tau),
        "use_ckks": True,
        "use_pqc": True,
        "pqc_server_id": str(pqc_server_id),
        "backend": "scu3",
    }


def compose_identity(
    config: dict,
    caller_identity: dict,
    *,
    method: str,
    use_ckks: bool,
    use_pqc: bool,
    execution_profile: dict | None = None,
    pqc_server_id: str = "competition-coordinator",
    keep_ratio: float | None = None,
    rounds: int | None = None,
    residual_decay: float | None = None,
    residual_clip_factor: float | None = None,
    residual_tau: float | None = None,
) -> dict:
    """Return the exact identity that production checkpointing must persist."""
    identity: dict = deepcopy(caller_identity)
    policy = config.get("execution_policy")
    if policy is None and execution_profile is not None:
        raise ValueError("Execution profile supplied without execution policy")
    if policy is not None:
        if policy != STRICT_POLICY:
            raise ValueError("Unsupported execution policy")
        if execution_profile is None:
            raise ValueError("Strict execution profile is required for identity binding")
        if execution_profile.get("policy") != STRICT_POLICY:
            raise ValueError("Execution profile does not match strict_repro_v1")
        identity = {
            "execution_identity_version": 1,
            "caller_identity": identity,
            "runtime": deepcopy(execution_profile),
        }
    if config.get("competition_public_budget") is not None:
        identity = {
            "competition_budget_identity_version": 1,
            "caller_identity": identity,
            "config": {key: deepcopy(value) for key, value in config.items() if key != "logging"},
        }
    effective = _effective_scu3(
        config, method, use_ckks, use_pqc, pqc_server_id,
        keep_ratio=keep_ratio, rounds=rounds, residual_decay=residual_decay,
        residual_clip_factor=residual_clip_factor, residual_tau=residual_tau,
    )
    if effective is not None:
        identity = {
            "research_scu3_identity_version": 1,
            "caller_identity": identity,
            "effective": effective,
        }
    return identity


def bind_identity(config, caller_identity, **kwargs):
    if not isinstance(caller_identity,dict) or not caller_identity:
        raise ValueError("A non-empty caller identity is required")
    return compose_identity(config,caller_identity,**kwargs)
