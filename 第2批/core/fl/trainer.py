from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from time import perf_counter
import numpy as np
import pandas as pd
import torch

from data import load_dataset, get_targets, make_subset, dirichlet_partition
from models import build_model
from utils.seed import set_seed, isolated_random_state
from utils.reproducibility import apply_policy, record_startup
from utils.runtime_identity import compose_identity, canonical_sha256
from crypto.support_audit import audit_pack_support
from utils.flatten import clone_state_dict, add_vector_delta_to_state, layer_slices, weighted_average_vectors, state_dict_to_vector
from sparsification import (select_global_topk_packs, select_balanced_layer_aware_packs, select_balanced_layer_aware_packs_by_count, apply_pack_mask, StableErrorFeedback, ResidualAwareBudgetController, ResidualAwareIntegerPackController, num_packs)
from sparsification.pack_topk import sparsification_error
from sparsification.support_policy import select_support, round_support_diagnostics
from sparsification.public_coordinates import PublicCoordinateCodec
from utils.layer_diagnostics import layer_update_diagnostics
from utils.numerical_guard import check_finite
from utils.checkpoint_validation import validate_data_indices_file
from crypto import PackedCKKSAggregator, PQCFLControlPlane
from .client import FLClient
from .detached_start import validate_defa, shifted_local_start
from .partial_start import validate_sa_pef, PartialErrorFeedback
from .metrics import evaluate
from .research_transport import uses_scu3, ResearchSCU3Aggregator


ADAPTIVE_EF_METHODS = {
    "balanced_ef_localcos",
    "balanced_ef_globalcos",
    "balanced_ef_hybrid",
    "balanced_ef_anchor_local_05_10",
    "balanced_ef_anchor_local_06_10",
    "balanced_ef_calib_local08",
    "balanced_ef_anchor_lhybrid_06_10",
    "balanced_ef_calib_lhybrid08",
    "balanced_ef_boost_local_08_10",
    "balanced_ef_softboost_local_08_095",
    "balanced_ef_veto_local_08_06",
    "balanced_ef_boost_veto_local_08_10",
    "balanced_ef_packwise_softboost_08_09",
    "balanced_ef_packwise_softboost_08_095",
    "balanced_ef_packwise_softboost_08_0925",
    "balanced_ef_packwise_softboost_085_095",
    "balanced_ef_late_packwise_softboost_08_095",
    "balanced_ef_packwise_magboost_08_09",
    "balanced_ef_packwise_veto_softboost_08_09",
    "balanced_ef_packwise_selective_boost_08_09",
}
EF_METHODS = {"balanced_ef", "balanced_ef_dynamic_budget", "balanced_ef_integer_budget", "balanced_ef_pack_schedule"} | ADAPTIVE_EF_METHODS


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_cost_event(path: Optional[Path], value: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with path.open("ab", buffering=0) as handle:
        handle.write(payload)
        os.fsync(handle.fileno())


def _serialize_torch_message(value: object) -> Tuple[bytes, float]:
    started = perf_counter()
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.getvalue(), perf_counter() - started


def _sync_cuda_for_timing(device: str) -> bool:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        return True
    return False


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _select_clients(num_clients: int, fraction: float, rng: np.random.Generator) -> List[int]:
    k = max(1, int(round(num_clients * fraction)))
    return sorted(rng.choice(np.arange(num_clients), size=k, replace=False).tolist())


def _stratified_holdout_indices(labels: np.ndarray, holdout_size: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically split indices into train/holdout with class balance.

    This is used only by the research-validation protocol.  The held-out
    validation examples come from the original training split; the official
    test set remains untouched until the end of a run.
    """
    labels = np.asarray(labels)
    n = int(labels.shape[0])
    holdout_size = int(holdout_size)
    if holdout_size <= 0 or holdout_size >= n:
        raise ValueError(f"research validation_size must be in [1, {n-1}], got {holdout_size}")
    rng = np.random.default_rng(int(seed))
    classes = np.unique(labels)
    base = holdout_size // len(classes)
    rem = holdout_size % len(classes)
    holdout = []
    for j, cls in enumerate(classes):
        idx = np.flatnonzero(labels == cls)
        take = base + (1 if j < rem else 0)
        if take > len(idx):
            raise ValueError(f"Not enough samples in class {cls} for stratified holdout")
        chosen = rng.choice(idx, size=take, replace=False)
        holdout.extend(chosen.tolist())
    holdout = np.asarray(sorted(holdout), dtype=np.int64)
    mask = np.ones(n, dtype=bool)
    mask[holdout] = False
    train = np.flatnonzero(mask).astype(np.int64)
    return train, holdout


def _safe_cosine(a: Optional[torch.Tensor], b: Optional[torch.Tensor], eps: float = 1e-12) -> float:
    if a is None or b is None:
        return 0.0
    a = a.detach().cpu().float()
    b = b.detach().cpu().float()
    if a.numel() != b.numel():
        return 0.0
    denom = torch.linalg.vector_norm(a, ord=2) * torch.linalg.vector_norm(b, ord=2) + eps
    if float(denom.item()) <= eps:
        return 0.0
    return float((torch.dot(a.reshape(-1), b.reshape(-1)) / denom).item())


def _measure_plain_selected_payload_mb(
    vectors: List[torch.Tensor],
    selected_indices: List[List[int]],
    pack_size: int,
) -> Tuple[float, float, List[int]]:
    """Measure exact plaintext payload bytes for the selected packs.

    This counts only the transmitted FP tensor payload (not Python/TCP headers
    or the tiny pack-index metadata), so it is directly comparable to the
    serialized-ciphertext payload metric used by real CKKS mode.
    """
    if not vectors:
        return 0.0, 0.0, []
    client_bytes: List[int] = []
    for vec, selected in zip(vectors, selected_indices):
        length = int(vec.numel())
        element_size = int(vec.element_size())
        total = 0
        for pack_idx in selected:
            start = int(pack_idx) * int(pack_size)
            end = min(start + int(pack_size), length)
            if end > start:
                total += (end - start) * element_size
        client_bytes.append(total)
    mean_mb = float(np.mean(client_bytes)) / (1024.0 ** 2) if client_bytes else 0.0
    total_mb = float(sum(client_bytes)) / (1024.0 ** 2)
    return mean_mb, total_mb, client_bytes


def _method_to_ef_mode(method: str) -> str:
    if method in {"balanced_ef", "balanced_ef_dynamic_budget", "balanced_ef_integer_budget", "balanced_ef_pack_schedule"}:
        return "fixed"
    if method == "balanced_ef_localcos":
        return "localcos"
    if method == "balanced_ef_globalcos":
        return "globalcos"
    if method == "balanced_ef_hybrid":
        return "hybrid"
    if method == "balanced_ef_anchor_local_05_10":
        return "anchored_local_05_10"
    if method == "balanced_ef_anchor_local_06_10":
        return "anchored_local_06_10"
    if method == "balanced_ef_calib_local08":
        return "calibrated_local08"
    if method == "balanced_ef_anchor_lhybrid_06_10":
        return "anchored_lhybrid_06_10"
    if method == "balanced_ef_calib_lhybrid08":
        return "calibrated_lhybrid08"
    if method == "balanced_ef_boost_local_08_10":
        return "boost_local_08_10"
    if method == "balanced_ef_softboost_local_08_095":
        return "softboost_local_08_095"
    if method == "balanced_ef_veto_local_08_06":
        return "veto_local_08_06"
    if method == "balanced_ef_boost_veto_local_08_10":
        return "boost_veto_local_08_10"
    if method == "balanced_ef_packwise_softboost_08_09":
        return "packwise_softboost_08_09"
    if method == "balanced_ef_packwise_softboost_08_095":
        return "packwise_softboost_08_095"
    if method == "balanced_ef_packwise_softboost_08_0925":
        return "packwise_softboost_08_0925"
    if method == "balanced_ef_packwise_softboost_085_095":
        return "packwise_softboost_085_095"
    if method == "balanced_ef_late_packwise_softboost_08_095":
        return "late_packwise_softboost_08_095"
    if method == "balanced_ef_packwise_magboost_08_09":
        return "packwise_magboost_08_09"
    if method == "balanced_ef_packwise_veto_softboost_08_09":
        return "packwise_veto_softboost_08_09"
    if method == "balanced_ef_packwise_selective_boost_08_09":
        return "packwise_selective_boost_08_09"
    raise ValueError(f"Method does not use error feedback: {method}")


def _select_sparse_update(
    method: str,
    update_vec: torch.Tensor,
    reference_state,
    layer_ranges,
    pack_size: int,
    keep_ratio: float,
    ef: StableErrorFeedback = None,
    client_id: int = 0,
    previous_global_update: Optional[torch.Tensor] = None,
    global_stability: float = 0.0,
    round_idx: int = 0,
    explicit_pack_budget: Optional[int] = None,
    support_policy: Optional[Dict] = None,
    coordinate_codec=None,
) -> Tuple[List[int], torch.Tensor, float, float, Dict[str, float]]:
    raw_vec = update_vec.detach().cpu().float()
    working_vec = raw_vec
    residual_norm = 0.0
    ef_stats: Dict[str, float] = {}

    if method in EF_METHODS:
        if ef is None:
            raise ValueError(f"{method} requires a StableErrorFeedback instance.")
        working_vec = ef.compensate(
            client_id,
            raw_vec,
            mode=_method_to_ef_mode(method),
            previous_global_update=previous_global_update,
            global_stability=global_stability,
            pack_size=pack_size,
            round_idx=round_idx,
        )

    if coordinate_codec is not None:
        if method not in {"balanced", "balanced_ef"}:
            raise ValueError("Public coordinates require a fixed balanced baseline")
        selected = list(range(coordinate_codec.budget))  # Wire packs, not original packs.
        sparse_vec = coordinate_codec.project(working_vec)
    elif method == "fedavg":
        selected = list(range(num_packs(raw_vec.numel(), pack_size)))
        sparse_vec = raw_vec
    elif method == "global_topk":
        selected = select_global_topk_packs(working_vec, pack_size, keep_ratio)
        sparse_vec = apply_pack_mask(working_vec, selected, pack_size)
    elif method in {"balanced"} | EF_METHODS:
        if support_policy is not None:
            if method not in {"balanced", "balanced_ef"}:
                raise ValueError("Support controls currently require a fixed balanced baseline")
            q = max(1, int(np.ceil(num_packs(working_vec.numel(), pack_size) * keep_ratio)))
            selected = select_support(working_vec, layer_ranges, pack_size, q, support_policy, round_idx)
        elif method in {"balanced_ef_integer_budget", "balanced_ef_pack_schedule"} and explicit_pack_budget is not None:
            selected = select_balanced_layer_aware_packs_by_count(
                working_vec, layer_ranges, pack_size, int(explicit_pack_budget)
            )
        else:
            selected = select_balanced_layer_aware_packs(working_vec, layer_ranges, pack_size, keep_ratio)
        sparse_vec = apply_pack_mask(working_vec, selected, pack_size)
    else:
        raise ValueError(f"Unsupported method: {method}")

    if method in EF_METHODS:
        residual = ef.update(client_id, raw_vec, working_vec, sparse_vec)
        residual_norm = float(torch.linalg.vector_norm(residual, ord=2).item())
        ef_stats = ef.last_stats(client_id)

    return selected, sparse_vec, sparsification_error(working_vec, sparse_vec), residual_norm, ef_stats


def run_experiment(
    config: Dict,
    method: str = "fedavg",
    keep_ratio: float = None,
    rounds: int = None,
    use_ckks: bool = False,
    residual_decay: float = None,
    residual_clip_factor: float = None,
    residual_tau: float = None,
    dynamic_budget_min: float = None,
    dynamic_budget_max: float = None,
    dynamic_budget_target_pressure: float = None,
    dynamic_budget_ema: float = None,
    dynamic_budget_warmup_rounds: int = None,
    integer_budget_min_packs: int = None,
    integer_budget_base_packs: int = None,
    integer_budget_max_packs: int = None,
    integer_budget_down_enter: float = None,
    integer_budget_down_exit: float = None,
    integer_budget_up_enter: float = None,
    integer_budget_up_exit: float = None,
    integer_budget_pressure_ema: float = None,
    integer_budget_down_patience: int = None,
    integer_budget_warmup_rounds: int = None,
    pack_schedule_switch_round: int = None,
    pack_schedule_high_packs: int = None,
    pack_schedule_low_packs: int = None,
    use_pqc: bool = False,
    pqc_server_id: str = "competition-coordinator",
    checkpoint_dir: Optional[str] = None,
    checkpoint_identity: Optional[Dict] = None,
    resume: bool = False,
    stop_after_round: Optional[int] = None,
    resume_observation_dir: Optional[str] = None,
    execution_profile: Optional[Dict] = None,
) -> pd.DataFrame:
    if resume_observation_dir is not None and (
        not resume or checkpoint_dir is None
        or not (Path(checkpoint_dir) / "checkpoint_last.pt").is_file()
    ):
        raise ValueError("Resume observation requires an actual checkpoint resume")
    use_scu3 = uses_scu3(config, method=method, use_ckks=use_ckks, use_pqc=use_pqc)
    legacy_pqc = use_pqc and not use_scu3
    if use_scu3 and resume and (checkpoint_dir is None or not (Path(checkpoint_dir) / "checkpoint_last.pt").is_file()):
        raise ValueError("SCU3 resume requires an existing checkpoint")
    if checkpoint_dir is not None:
        if method not in {"fedavg", "balanced", "balanced_ef", "global_topk"} or legacy_pqc:
            raise ValueError("Round checkpoints currently support fixed baselines without PQC sessions only")
        if checkpoint_identity is None:
            raise ValueError("A full run identity is required for checkpointing")
    actual_profile = apply_policy(config.get("execution_policy"), config["training"].get("device", "auto"))
    if execution_profile is not None and canonical_sha256(execution_profile) != canonical_sha256(actual_profile):
        raise RuntimeError("Entry execution profile differs from active trainer profile")
    execution_profile = actual_profile
    record_startup(checkpoint_dir, execution_profile, resume)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = resolve_device(config["training"].get("device", "auto"))
    research_diag_cfg = config.get("research_diagnostics", {})
    shadow_plaintext_update_loss = bool(research_diag_cfg.get("shadow_plaintext_update_loss", False))
    support_policy = config.get("support_policy")
    public_coordinates = config.get("public_coordinates")
    if public_coordinates is not None:
        if support_policy is not None or method not in {"balanced", "balanced_ef"}:
            raise ValueError("Public coordinate controls cannot be combined with another support controller")
        if legacy_pqc or shadow_plaintext_update_loss:
            raise ValueError("Public coordinate codec currently supports plain/CKKS without PQC or shadow diagnostics")
    if support_policy is not None and method not in {"balanced", "balanced_ef"}:
        raise ValueError("Support controls currently require a fixed balanced baseline")

    from .public_budget import validate_trainer_config, choose_budget
    public_budget_policy = validate_trainer_config(config, method, legacy_pqc)

    full_train_set, heldout_test_set, num_classes = load_dataset(
        config["dataset"]["name"], config["dataset"]["data_dir"],
        augment=bool(config["dataset"].get("augment", False)),
    )
    research_protocol = config.get("research_protocol", {})
    validation_size = int(research_protocol.get("validation_size", 0) or 0)
    validation_seed_offset = int(research_protocol.get("validation_seed_offset", 100003))
    full_labels = get_targets(full_train_set).numpy()
    if validation_size > 0:
        train_idx, val_idx = _stratified_holdout_indices(
            full_labels, validation_size, seed + validation_seed_offset
        )
        train_set = make_subset(full_train_set, train_idx)
        evaluation_set = make_subset(full_train_set, val_idx, deterministic=True)
        labels = full_labels[train_idx]
        evaluation_split = "validation"
    else:
        train_set = full_train_set
        evaluation_set = heldout_test_set
        labels = full_labels
        evaluation_split = "test"
    partitions = dirichlet_partition(labels, int(config["dataset"]["num_clients"]), float(config["dataset"].get("noniid_alpha", 0.5)), seed=seed)
    if checkpoint_dir is not None:
        split_dir = Path(checkpoint_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
        index_arrays = {"train_indices": train_idx if validation_size > 0 else np.arange(len(labels)),
                        "validation_indices": val_idx if validation_size > 0 else np.array([], dtype=np.int64)}
        index_arrays.update({f"client_{cid}": np.asarray(indices, dtype=np.int64) for cid, indices in partitions.items()})

    clients = [
        FLClient(
            cid,
            make_subset(train_set, partitions[cid]),
            config["model"]["name"],
            num_classes,
            device,
            int(config["training"]["batch_size"]),
            float(config["training"]["lr"]),
            int(config["training"]["local_epochs"]),
        )
        for cid in range(int(config["dataset"]["num_clients"]))
    ]

    model = build_model(config["model"]["name"], num_classes=num_classes).to(device)
    global_state = clone_state_dict(model.cpu().state_dict())
    ranges = layer_slices(global_state)
    pack_size = int(config["sparsification"].get("pack_size", 4096))
    keep_ratio = float(keep_ratio if keep_ratio is not None else config["sparsification"].get("keep_ratio", 0.1))
    rounds = int(rounds if rounds is not None else config["training"].get("rounds", 50))
    residual_decay = float(residual_decay if residual_decay is not None else config["sparsification"].get("residual_decay", 0.5))
    residual_clip_factor = residual_clip_factor if residual_clip_factor is not None else config["sparsification"].get("residual_clip_factor", 1.0)
    residual_clip_factor = None if residual_clip_factor is None else float(residual_clip_factor)
    sa_pef_coefficient = validate_sa_pef(config.get("sa_pef"), method, residual_decay,
                                       residual_clip_factor, public_coordinates, legacy_pqc,
                                       method == "balanced_ef_pack_schedule", config.get("defa_fl"))
    defa_coefficient = validate_defa(config.get("defa_fl"), method, residual_decay,
                                     residual_clip_factor, public_coordinates, legacy_pqc, method == "balanced_ef_pack_schedule")
    residual_tau = float(residual_tau if residual_tau is not None else config["sparsification"].get("residual_tau", 1.0))
    ef = (PartialErrorFeedback(sa_pef_coefficient) if sa_pef_coefficient is not None
          else StableErrorFeedback(residual_decay, residual_clip_factor, tau=residual_tau))

    dynamic_budget_enabled = method == "balanced_ef_dynamic_budget"
    dynamic_cfg = config.get("dynamic_budget", {})
    dynamic_budget_min = float(dynamic_budget_min if dynamic_budget_min is not None else dynamic_cfg.get("min_ratio", 0.05))
    dynamic_budget_max = float(dynamic_budget_max if dynamic_budget_max is not None else dynamic_cfg.get("max_ratio", 0.15))
    dynamic_budget_target_pressure = float(
        dynamic_budget_target_pressure if dynamic_budget_target_pressure is not None else dynamic_cfg.get("target_pressure", 2.50)
    )
    dynamic_budget_ema = float(dynamic_budget_ema if dynamic_budget_ema is not None else dynamic_cfg.get("ema", 0.30))
    dynamic_budget_warmup_rounds = int(
        dynamic_budget_warmup_rounds if dynamic_budget_warmup_rounds is not None else dynamic_cfg.get("warmup_rounds", 3)
    )
    budget_controller = (
        ResidualAwareBudgetController(
            base_ratio=keep_ratio,
            min_ratio=dynamic_budget_min,
            max_ratio=dynamic_budget_max,
            target_pressure=dynamic_budget_target_pressure,
            ema=dynamic_budget_ema,
            warmup_rounds=dynamic_budget_warmup_rounds,
        )
        if dynamic_budget_enabled
        else None
    )

    integer_budget_enabled = method == "balanced_ef_integer_budget"
    integer_cfg = config.get("integer_pack_budget", {})
    default_base_packs = max(1, int(np.ceil(num_packs(state_dict_to_vector(global_state).numel(), pack_size) * keep_ratio)))
    integer_budget_min_packs = int(integer_budget_min_packs if integer_budget_min_packs is not None else integer_cfg.get("min_packs", max(1, default_base_packs - 1)))
    integer_budget_base_packs = int(integer_budget_base_packs if integer_budget_base_packs is not None else integer_cfg.get("base_packs", default_base_packs))
    integer_budget_max_packs = int(integer_budget_max_packs if integer_budget_max_packs is not None else integer_cfg.get("max_packs", default_base_packs + 1))
    integer_budget_down_enter = float(integer_budget_down_enter if integer_budget_down_enter is not None else integer_cfg.get("down_enter", 1.10))
    integer_budget_down_exit = float(integer_budget_down_exit if integer_budget_down_exit is not None else integer_cfg.get("down_exit", 1.20))
    integer_budget_up_enter = float(integer_budget_up_enter if integer_budget_up_enter is not None else integer_cfg.get("up_enter", 1.50))
    integer_budget_up_exit = float(integer_budget_up_exit if integer_budget_up_exit is not None else integer_cfg.get("up_exit", 1.30))
    integer_budget_pressure_ema = float(integer_budget_pressure_ema if integer_budget_pressure_ema is not None else integer_cfg.get("pressure_ema", 0.50))
    integer_budget_down_patience = int(integer_budget_down_patience if integer_budget_down_patience is not None else integer_cfg.get("down_patience", 2))
    integer_budget_warmup_rounds = int(integer_budget_warmup_rounds if integer_budget_warmup_rounds is not None else integer_cfg.get("warmup_rounds", 3))
    integer_budget_controller = (
        ResidualAwareIntegerPackController(
            base_packs=integer_budget_base_packs,
            min_packs=integer_budget_min_packs,
            max_packs=integer_budget_max_packs,
            down_enter=integer_budget_down_enter,
            down_exit=integer_budget_down_exit,
            up_enter=integer_budget_up_enter,
            up_exit=integer_budget_up_exit,
            pressure_ema=integer_budget_pressure_ema,
            down_patience=integer_budget_down_patience,
            warmup_rounds=integer_budget_warmup_rounds,
        )
        if integer_budget_enabled
        else None
    )

    # Equal-budget ablation baseline: a hand-written 6->5 stage schedule.
    # This is intentionally NOT residual-aware; it tests whether the adaptive
    # controller adds value beyond a simple round-based schedule.
    pack_schedule_enabled = method == "balanced_ef_pack_schedule"
    pack_schedule_switch_round = int(pack_schedule_switch_round if pack_schedule_switch_round is not None else 12)
    pack_schedule_high_packs = int(pack_schedule_high_packs if pack_schedule_high_packs is not None else default_base_packs)
    pack_schedule_low_packs = int(pack_schedule_low_packs if pack_schedule_low_packs is not None else max(1, default_base_packs - 1))
    if pack_schedule_switch_round < 0:
        raise ValueError("pack_schedule_switch_round must be >= 0")
    if pack_schedule_high_packs < 1 or pack_schedule_low_packs < 1:
        raise ValueError("pack schedule pack counts must be >= 1")

    # IMPORTANT: --use-ckks now means *real* TenSEAL CKKS.
    # We intentionally fail fast if TenSEAL is unavailable instead of silently
    # reporting an estimated CKKS communication cost while doing plaintext aggregation.
    if public_budget_policy is not None:
        # Retain the codec's existing tail/body guards; reject illegal bounds
        # before key creation or local SGD. No 1/2-pack special case is added.
        for declared_budget in sorted({public_budget_policy[key] for key in ("min_packs", "initial_packs", "max_packs")}):
            PublicCoordinateCodec(state_dict_to_vector(global_state).numel(), ranges, pack_size,
                declared_budget, public_coordinates, 1,
                model_shapes={name:tuple(value.shape) for name,value in global_state.items()})
    checkpoint_identity = compose_identity(
        config, checkpoint_identity, method=method, use_ckks=use_ckks, use_pqc=use_pqc,
        execution_profile=execution_profile, pqc_server_id=pqc_server_id,
        keep_ratio=keep_ratio, rounds=rounds, residual_decay=residual_decay,
        residual_clip_factor=residual_clip_factor, residual_tau=residual_tau)
    cost_ledger_path = (
        Path(checkpoint_dir) / "cost_ledger.jsonl" if checkpoint_dir is not None else None
    )
    runtime_attempt_id = config.get("logging", {}).get("attempt_id")
    if use_scu3:
        effective = checkpoint_identity["effective"]
        # Fail before creating keys or changing data-index artifacts on a mismatched resume.
        existing = Path(checkpoint_dir) / "checkpoint_last.pt" if checkpoint_dir is not None else None
        if existing is not None and existing.exists():
            saved_checkpoint = torch.load(existing, map_location="cpu", weights_only=False)
            if not resume or saved_checkpoint["identity"] != checkpoint_identity:
                raise ValueError("SCU3 checkpoint identity/configuration does not match this run")
            if saved_checkpoint["completed_round"] >= rounds:
                raise ValueError("SCU3 target already complete; verify existing artifacts instead of creating new sessions")
        aggregator = ResearchSCU3Aggregator(
            client_ids=list(range(len(clients))), pack_size=pack_size,
            parameters={"poly_modulus_degree": int(config.get("ckks", {}).get("poly_modulus_degree", 8192)),
                        "global_scale": float(config.get("ckks", {}).get("global_scale", 2**40)),
                        "coeff_mod_bit_sizes": config.get("ckks", {}).get("coeff_mod_bit_sizes", [60,40,40,60])},
            effective=effective, run_identity=checkpoint_identity, server_id=str(pqc_server_id),
            cost_ledger_path=cost_ledger_path, attempt_id=runtime_attempt_id)
    else:
        aggregator = PackedCKKSAggregator(
            pack_size=pack_size,
            measured_full_update_mb=float(config.get("ckks", {}).get("measured_full_update_mb", 92.45)),
            use_real_tenseal=bool(use_ckks),
            poly_modulus_degree=int(config.get("ckks", {}).get("poly_modulus_degree", 8192)),
            global_scale=float(config.get("ckks", {}).get("global_scale", 2 ** 40)),
            coeff_mod_bit_sizes=config.get("ckks", {}).get("coeff_mod_bit_sizes", [60, 40, 40, 60]),
            strict_real_tenseal=True,
            weighting_mode=config.get("ckks", {}).get("weighting_mode", "server_multiply"),
        )

    if use_pqc and not use_ckks:
        raise ValueError("Competition PQC integration currently authenticates the real CKKS data plane; set use_ckks=True.")
    pqc_control = (
        PQCFLControlPlane.establish(
            [str(cid) for cid in range(len(clients))],
            server_id=str(pqc_server_id),
        )
        if legacy_pqc
        else None
    )
    pqc_handshake_stats = aggregator.handshake_stats if use_scu3 else (pqc_control.stats if pqc_control is not None else None)

    previous_global_update: Optional[torch.Tensor] = None
    previous_previous_global_update: Optional[torch.Tensor] = None

    logs = []
    start_round = 1
    resume_count = 0
    if checkpoint_dir is not None:
        from utils.checkpointing import load_round, save_round
        checkpoint_path = Path(checkpoint_dir) / "checkpoint_last.pt"
        indices_path = Path(checkpoint_dir) / "data_indices.npz"
        indices_manifest_path = Path(checkpoint_dir) / "data_indices.sha256.json"
        if checkpoint_path.exists():
            if not indices_manifest_path.is_file():
                raise ValueError("Checkpoint exists but frozen data-index manifest is missing")
            try:
                indices_manifest = json.loads(indices_manifest_path.read_text(encoding="utf-8"))
                expected_indices_sha256 = str(indices_manifest["sha256"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ValueError("Frozen data-index manifest is malformed") from exc
            validate_data_indices_file(
                indices_path,
                expected_sha256=expected_indices_sha256,
                expected_arrays=index_arrays,
            )
        else:
            if indices_path.exists() != indices_manifest_path.exists():
                raise ValueError("Incomplete data-index artifacts exist without a checkpoint")
            if indices_path.exists():
                try:
                    indices_manifest = json.loads(indices_manifest_path.read_text(encoding="utf-8"))
                    expected_indices_sha256 = str(indices_manifest["sha256"])
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise ValueError("Frozen data-index manifest is malformed") from exc
                validate_data_indices_file(
                    indices_path, expected_sha256=expected_indices_sha256,
                    expected_arrays=index_arrays,
                )
            else:
                temporary_indices = indices_path.with_suffix(".npz.tmp")
                with temporary_indices.open("wb") as handle:
                    np.savez_compressed(handle, **index_arrays)
                os.replace(temporary_indices, indices_path)
                indices_sha256 = validate_data_indices_file(indices_path, expected_arrays=index_arrays)
                temporary_manifest = indices_manifest_path.with_suffix(".json.tmp")
                temporary_manifest.write_text(
                    json.dumps({"sha256": indices_sha256, "arrays": sorted(index_arrays)}, indent=2),
                    encoding="utf-8",
                )
                os.replace(temporary_manifest, indices_manifest_path)
        if checkpoint_path.exists():
            if not resume:
                raise ValueError("Checkpoint exists; use --resume or a separate output directory")
            saved = load_round(
                checkpoint_path, checkpoint_identity, ef, rng,
                expected_model_state=global_state,
                allowed_client_ids=set(range(len(clients))), expected_max_round=rounds,
                expected_cohorts=config.get("research_protocol", {}).get("expected_resume_cohorts"),
                require_ef_state=method in EF_METHODS,
            )
            global_state = clone_state_dict(saved["global_state"])
            previous_global_update = saved["previous_global_update"]
            previous_previous_global_update = saved["previous_previous_global_update"]
            logs = saved["logs"]
            start_round = int(saved["completed_round"]) + 1
            resume_count = int(saved.get("resume_count", 0)) + 1
            if start_round > rounds + 1:
                raise ValueError("Checkpoint is beyond the target round count")
            if resume_observation_dir is not None:
                from utils.resume_observation import write_live_observation
                write_live_observation(
                    resume_observation_dir, checkpoint_path=checkpoint_path,
                    data_indices_path=indices_path, next_round=start_round,
                    identity=checkpoint_identity, completed_round=start_round - 1,
                    global_state=global_state, ef=ef,
                    previous_global_update=previous_global_update,
                    previous_previous_global_update=previous_previous_global_update,
                    rng=rng, logs=logs, resume_count=resume_count,
                )
            print(f"RESUME from round {start_round}; CKKS fresh context={bool(use_ckks)}", flush=True)
    last_round = min(rounds, int(stop_after_round)) if stop_after_round is not None else rounds
    for rnd in range(start_round, last_round + 1):
        round_gpu_synchronized = _sync_cuda_for_timing(device)
        round_start = perf_counter()
        global_stability = max(0.0, _safe_cosine(previous_global_update, previous_previous_global_update))

        public_budget_decision = (choose_budget(public_budget_policy, logs, rnd)
                                  if public_budget_policy is not None else None)

        selected_clients = _select_clients(len(clients), float(config["training"].get("client_fraction", 0.5)), rng)
        model_wire, model_serialize_time_s = _serialize_torch_message(global_state)
        model_wire_sha256 = hashlib.sha256(model_wire).hexdigest()
        model_downlink_receipts = [
            {
                "message_type": "model_downlink", "direction": "coordinator_to_client",
                "sender_role": "coordinator", "receiver_role": f"client:{cid}",
                "client_id": str(cid), "round": int(rnd), "session_id": None,
                "serialized_bytes": len(model_wire), "serialized_sha256": model_wire_sha256,
                "measurement_kind": "application_serialized",
            }
            for cid in selected_clients
        ]
        _append_cost_event(cost_ledger_path, {
            "schema": "securefl_cost_event_v1", "event": "model_downlink",
            "created_utc": _utc_now(), "round": int(rnd), "outcome": "committed",
            "run_identity_sha256": canonical_sha256(checkpoint_identity),
            "attempt_id": runtime_attempt_id,
            "message_receipts": model_downlink_receipts,
            "timing": {"stage": "model_downlink_serialize", "duration_s": model_serialize_time_s,
                       "timer": "perf_counter", "gpu_synchronized": False},
            "scope": "one actual application serialization reused for identical logical recipients; not network traffic",
        })
        defa_shift_norms = []
        sa_pef_shift_norms = []
        def local_start_for_client(cid):
            if sa_pef_coefficient is not None:
                local_state, shift_norm = shifted_local_start(global_state, ef.residual_copy(cid), sa_pef_coefficient)
                check_finite(rnd, "sa_pef_shifted_start", list(local_state.items()), [("shift_norm", shift_norm)])
                sa_pef_shift_norms.append(shift_norm)
                return local_state
            if defa_coefficient is None:
                return global_state
            local_state, shift_norm = shifted_local_start(global_state, ef.residual_copy(cid), defa_coefficient)
            check_finite(rnd, "defa_shifted_start", list(local_state.items()), [("shift_norm", shift_norm)])
            defa_shift_norms.append(shift_norm)
            return local_state
        _sync_cuda_for_timing(device)
        client_train_started = perf_counter()
        if config["training"].get("paired_client_rng", False):
            updates = []
            for cid in selected_clients:
                local_seed = int(np.random.SeedSequence([seed, rnd, cid]).generate_state(1)[0])
                with isolated_random_state(local_seed):
                    updates.append(clients[cid].local_train(local_start_for_client(cid)))
        else:
            updates = [clients[cid].local_train(local_start_for_client(cid)) for cid in selected_clients]
        _sync_cuda_for_timing(device)
        client_train_time_s = perf_counter() - client_train_started
        total_samples = sum(u.num_samples for u in updates)
        weights = [u.num_samples / total_samples for u in updates]

        check_finite(rnd, "local_updates", [(f"client_{u.client_id}", u.vector) for u in updates],
                     [(f"client_{u.client_id}_train_loss", u.train_loss) for u in updates])
        sparsify_started = perf_counter()
        coordinate_codec = (PublicCoordinateCodec(
            state_dict_to_vector(global_state).numel(), ranges, pack_size,
            (public_budget_decision["public_budget_packs"] if public_budget_decision is not None else
             max(1, int(np.ceil(num_packs(state_dict_to_vector(global_state).numel(), pack_size) * keep_ratio)))),
            public_coordinates, rnd,
            model_shapes={name:tuple(value.shape) for name,value in global_state.items()}) if public_coordinates is not None else None)
        selected_pack_sets, sparse_vectors, sparse_errs, residual_norms = [], [], [], []
        gammas, local_scores, global_scores, mag_gates = [], [], [], []
        clip_scales, clip_discarded_norms, ef_balance_defects = [], [], []
        sa_pef_balance_defects = []
        gamma_mins, gamma_maxs, gamma_stds, pack_active_ratios = [], [], [], []
        requested_keep_ratios, actual_budget_ratios, residual_pressures, selected_pack_budgets = [], [], [], []
        smoothed_residual_pressures, budget_actions = [], []
        total_model_packs = num_packs(state_dict_to_vector(global_state).numel(), pack_size)
        for update in updates:
            client_keep_ratio = keep_ratio
            explicit_pack_budget = None
            if pack_schedule_enabled:
                explicit_pack_budget = (
                    pack_schedule_high_packs
                    if rnd <= pack_schedule_switch_round
                    else pack_schedule_low_packs
                )
                explicit_pack_budget = max(1, min(total_model_packs, int(explicit_pack_budget)))
                client_keep_ratio = explicit_pack_budget / max(total_model_packs, 1)
                requested_keep_ratios.append(float(client_keep_ratio))
                actual_budget_ratios.append(float(client_keep_ratio))
                # The schedule baseline does not inspect residual pressure.
                residual_pressures.append(0.0)
                smoothed_residual_pressures.append(0.0)
                selected_pack_budgets.append(float(explicit_pack_budget))
                budget_actions.append("schedule-high" if rnd <= pack_schedule_switch_round else "schedule-low")
            elif budget_controller is not None:
                budget_stats = budget_controller.choose_ratio(
                    client_id=update.client_id,
                    raw_update=update.vector,
                    residual_norm=ef.residual_norm(update.client_id),
                    round_idx=rnd,
                    total_packs=total_model_packs,
                )
                client_keep_ratio = float(budget_stats["smoothed_keep_ratio"])
                requested_keep_ratios.append(client_keep_ratio)
                actual_budget_ratios.append(float(budget_stats["actual_keep_ratio"]))
                residual_pressures.append(float(budget_stats["residual_pressure"]))
                smoothed_residual_pressures.append(float(budget_stats["residual_pressure"]))
                selected_pack_budgets.append(float(budget_stats["selected_packs_budget"]))
                budget_actions.append("continuous")
            elif integer_budget_controller is not None:
                budget_stats = integer_budget_controller.choose_packs(
                    client_id=update.client_id,
                    raw_update=update.vector,
                    residual_norm=ef.residual_norm(update.client_id),
                    round_idx=rnd,
                    total_packs=total_model_packs,
                )
                explicit_pack_budget = int(budget_stats["selected_packs_budget"])
                client_keep_ratio = explicit_pack_budget / max(total_model_packs, 1)
                requested_keep_ratios.append(float(client_keep_ratio))
                actual_budget_ratios.append(float(budget_stats["actual_keep_ratio"]))
                residual_pressures.append(float(budget_stats["residual_pressure"]))
                smoothed_residual_pressures.append(float(budget_stats["smoothed_residual_pressure"]))
                selected_pack_budgets.append(float(explicit_pack_budget))
                budget_actions.append(str(budget_stats["action"]))
            else:
                requested_keep_ratios.append(float(keep_ratio))
                actual_budget_ratios.append(float(max(1, int(np.ceil(total_model_packs * keep_ratio))) / total_model_packs))
                residual_pressures.append(0.0)
                smoothed_residual_pressures.append(0.0)
                selected_pack_budgets.append(float(max(1, int(np.ceil(total_model_packs * keep_ratio)))))
                budget_actions.append("fixed")

            selected, sparse_vec, err, res_norm, ef_stats = _select_sparse_update(
                method,
                update.vector,
                global_state,
                ranges,
                pack_size,
                client_keep_ratio,
                ef,
                update.client_id,
                previous_global_update=previous_global_update,
                global_stability=global_stability,
                round_idx=rnd,
                explicit_pack_budget=explicit_pack_budget,
                support_policy=support_policy,
                coordinate_codec=coordinate_codec,
            )
            selected_pack_sets.append(selected)
            sparse_vectors.append(sparse_vec)
            sparse_errs.append(err)
            residual_norms.append(res_norm)
            if ef_stats:
                clip_scales.append(float(ef_stats["residual_clip_scale"]))
                clip_discarded_norms.append(float(ef_stats["residual_clip_discarded_l2"]))
                ef_balance_defects.append(float(ef_stats["ef_balance_defect_l2"]))
                if sa_pef_coefficient is not None:
                    sa_pef_balance_defects.append(float(ef_stats["sa_pef_balance_defect_l2"]))
                gammas.append(float(ef_stats.get("gamma", 0.0)))
                local_scores.append(float(ef_stats.get("local_score", 0.0)))
                global_scores.append(float(ef_stats.get("global_score", 0.0)))
                mag_gates.append(float(ef_stats.get("magnitude_gate", 0.0)))
                gamma_mins.append(float(ef_stats.get("gamma_min", ef_stats.get("gamma", 0.0))))
                gamma_maxs.append(float(ef_stats.get("gamma_max", ef_stats.get("gamma", 0.0))))
                gamma_stds.append(float(ef_stats.get("gamma_std", 0.0)))
                pack_active_ratios.append(float(ef_stats.get("pack_active_ratio", 0.0)))

        check_finite(rnd, "compression", [(f"sparse_{i}", v) for i, v in enumerate(sparse_vectors)] +
                     [(f"residual_{i}", v) for i, v in ef.state_dict()["buffers"].items()])
        wire_vectors = ([coordinate_codec.encode(v) for v in sparse_vectors]
                        if coordinate_codec is not None else sparse_vectors)
        sparsify_ef_time_s = perf_counter() - sparsify_started
        # Exact selected-pack plaintext payload, measured for both modes.
        # This lets us quantify the ciphertext expansion factor without relying
        # on the old 92.45 MB estimate.
        mean_plain_payload_mb, total_plain_payload_mb, _ = _measure_plain_selected_payload_mb(
            wire_vectors, selected_pack_sets, pack_size
        )

        plain_upload_receipts = []
        plain_upload_serialize_time_s = 0.0
        if not use_ckks:
            for cid, vector, selected in zip(selected_clients, wire_vectors, selected_pack_sets):
                wire, elapsed = _serialize_torch_message({
                    "client_id": int(cid), "round": int(rnd),
                    "selected_pack_indices": [int(value) for value in selected],
                    "encoded_update": vector.detach().cpu(),
                })
                plain_upload_serialize_time_s += elapsed
                plain_upload_receipts.append({
                    "message_type": "plain_client_upload", "direction": "client_to_aggregator",
                    "sender_role": f"client:{cid}", "receiver_role": "aggregator",
                    "client_id": str(cid), "round": int(rnd), "session_id": None,
                    "serialized_bytes": len(wire), "serialized_sha256": hashlib.sha256(wire).hexdigest(),
                    "measurement_kind": "application_serialized",
                })
            _append_cost_event(cost_ledger_path, {
                "schema": "securefl_cost_event_v1", "event": "plain_client_uploads",
                "created_utc": _utc_now(), "round": int(rnd), "outcome": "committed",
                "run_identity_sha256": canonical_sha256(checkpoint_identity),
                "attempt_id": runtime_attempt_id,
                "message_receipts": plain_upload_receipts,
                "timing": {"stage": "plain_upload_serialize", "duration_s": plain_upload_serialize_time_s,
                           "timer": "perf_counter", "gpu_synchronized": False},
                "scope": "actual serialization of the in-process aggregator input; not network traffic",
            })

        if use_scu3:
            aggregator.set_layout(coordinate_codec)
        if use_ckks:
            # Encrypt the *actual sparse/EF-compensated vectors* selected by the
            # communication algorithm. The global model is updated from the
            # decrypted CKKS aggregate returned here; no plaintext weighted
            # average is used as the training result in CKKS mode.
            agg_info = aggregator.aggregate_sparse_vectors(
                wire_vectors,
                weights,
                selected_pack_sets,
                client_ids=[str(cid) for cid in selected_clients] if use_pqc else None,
                round_index=rnd if use_pqc else None,
                upload_authenticator=(pqc_control.authenticate_encrypted_uploads if pqc_control is not None else None),
            )
            agg_vec = agg_info["aggregated"]
            if coordinate_codec is not None:
                agg_vec = coordinate_codec.decode(agg_vec)
            mean_comm = float(agg_info["mean_comm_MB"])
            total_comm = float(agg_info.get("total_comm_MB", 0.0))
            decryptor_comm = float(agg_info.get("server_to_decryptor_MB", 0.0))
            mean_upload_ratio = float(agg_info["mean_upload_ratio"])
            ckks_err = float(agg_info.get("ckks_relative_error", 0.0))
            ckks_abs_error_l2 = float(agg_info.get("ckks_absolute_error_l2", 0.0))
            plaintext_aggregate_l2 = float(agg_info.get("plaintext_aggregate_l2", 0.0))
            decrypted_aggregate_l2 = float(agg_info.get("decrypted_aggregate_l2", 0.0))
            ckks_noise_to_update_ratio = float(agg_info.get("ckks_noise_to_update_ratio", ckks_err))
            ckks_update_cosine = float(agg_info.get("ckks_update_cosine", 1.0))
            ckks_update_norm_ratio = float(agg_info.get("ckks_update_norm_ratio", 1.0))
            ckks_parallel_error_ratio = float(agg_info.get("ckks_parallel_error_ratio", 0.0))
            ckks_orthogonal_error_ratio = float(agg_info.get("ckks_orthogonal_error_ratio", ckks_err))
            encrypt_time_s = float(agg_info.get("encrypt_time_s", 0.0))
            aggregate_time_s = float(agg_info.get("aggregate_time_s", 0.0))
            decrypt_time_s = float(agg_info.get("decrypt_time_s", 0.0))
            used_real_tenseal = bool(agg_info.get("used_real_tenseal", False))
            server_has_secret_key = bool(agg_info.get("server_has_secret_key", False))
            pqc_authenticated = bool(agg_info.get("pqc_authenticated", False))
            pqc_verified_uploads = int(agg_info.get("pqc_verified_uploads", 0))
            pqc_rejected_uploads = int(agg_info.get("pqc_rejected_uploads", 0))
            pqc_round_auth_time_s = float(agg_info.get("pqc_round_auth_time_s", 0.0))
            pqc_round_auth_overhead_bytes = int(agg_info.get("pqc_round_auth_overhead_bytes", 0))
        else:
            agg_vec = weighted_average_vectors(wire_vectors, weights)
            if coordinate_codec is not None:
                agg_vec = coordinate_codec.decode(agg_vec)
            mean_upload_ratio = float(np.mean([len(s) for s in selected_pack_sets])) / max(num_packs(agg_vec.numel(), pack_size), 1)
            mean_comm = mean_plain_payload_mb
            total_comm = total_plain_payload_mb
            decryptor_comm = 0.0
            ckks_err = 0.0
            ckks_abs_error_l2 = 0.0
            plaintext_aggregate_l2 = float(torch.linalg.vector_norm(agg_vec.detach().cpu().double(), ord=2).item())
            decrypted_aggregate_l2 = plaintext_aggregate_l2
            ckks_noise_to_update_ratio = 0.0
            ckks_update_cosine = 1.0
            ckks_update_norm_ratio = 1.0
            ckks_parallel_error_ratio = 0.0
            ckks_orthogonal_error_ratio = 0.0
            encrypt_time_s = 0.0
            aggregate_time_s = 0.0
            decrypt_time_s = 0.0
            used_real_tenseal = False
            server_has_secret_key = False
            pqc_authenticated = False
            pqc_verified_uploads = 0
            pqc_rejected_uploads = 0
            pqc_round_auth_time_s = 0.0
            pqc_round_auth_overhead_bytes = 0

        if coordinate_codec is not None:
            # Pack-equivalent model budget; all encoded wire packs are sent.
            mean_upload_ratio = coordinate_codec.budget / num_packs(coordinate_codec.length, pack_size)
        check_finite(rnd, "aggregate", [("aggregate", agg_vec)])
        layer_update_row = (layer_update_diagnostics(
            ranges, state_dict_to_vector(global_state), [u.vector for u in updates], sparse_vectors, agg_vec)
            if research_diag_cfg.get("layer_updates", False) else {})
        # V10 research diagnostic: evaluate the *same pre-update model* under
        # the experiment-side plaintext sparse aggregate. This does not alter
        # the CKKS training trajectory and does not expose plaintext to the
        # logical aggregation server. It asks a more utility-relevant question
        # than raw L2 error: would the plaintext and CKKS updates cause similar
        # one-step test loss/accuracy from the same model state?
        shadow_plain_metrics = None
        if shadow_plaintext_update_loss and use_ckks:
            plain_ref = agg_info.get("_diagnostic_plaintext_reference")
            if isinstance(plain_ref, torch.Tensor):
                with isolated_random_state():
                    shadow_state = add_vector_delta_to_state(global_state, plain_ref)
                    shadow_model = build_model(config["model"]["name"], num_classes=num_classes)
                    shadow_model.load_state_dict(shadow_state, strict=True)
                    shadow_model.to(device)
                    shadow_plain_metrics = evaluate(
                        shadow_model, evaluation_set, int(config["training"]["batch_size"]), device
                    )
                    shadow_model.cpu()
                    del shadow_model

        previous_previous_global_update = previous_global_update
        previous_global_update = agg_vec.detach().cpu().float().clone()

        global_state = add_vector_delta_to_state(global_state, agg_vec)
        check_finite(rnd, "global_model", list(global_state.items()))
        _sync_cuda_for_timing(device)
        evaluation_started = perf_counter()
        model.load_state_dict(global_state, strict=True)
        model.to(device)
        metrics = evaluate(model, evaluation_set, int(config["training"]["batch_size"]), device,
                           per_class=bool(research_diag_cfg.get("per_class", False)))
        _sync_cuda_for_timing(device)
        evaluation_time_s = perf_counter() - evaluation_started
        model.cpu()

        check_finite(rnd, "evaluation", scalars=[("validation_loss", metrics["test_loss"])])
        crypto_total_time_s = encrypt_time_s + aggregate_time_s + decrypt_time_s
        _sync_cuda_for_timing(device)
        round_total_time_s = perf_counter() - round_start
        ckks_expansion_factor = (
            mean_comm / mean_plain_payload_mb
            if use_ckks and mean_plain_payload_mb > 0.0
            else 1.0
        )

        support_stats = audit_pack_support(selected_pack_sets,
            coordinate_codec.output_length if coordinate_codec is not None else int(agg_vec.numel()), pack_size)
        model_downlink_serialized_bytes_total = len(model_wire) * len(selected_clients)
        if use_scu3:
            current_receipts = agg_info["transport_record"]["message_receipts"]
            client_upload_serialized_bytes_total = sum(
                int(item["serialized_bytes"]) for item in current_receipts
                if item["message_type"] == "secure_client_upload"
            )
            aggregate_to_key_owner_serialized_bytes = sum(
                int(item["serialized_bytes"]) for item in current_receipts
                if item["message_type"] == "aggregate_ciphertext_to_key_owner"
            )
            secure_setup_serialized_bytes = sum(
                int(item["serialized_bytes"]) for item in current_receipts
                if item["message_type"] in {
                    "mlkem_mldsa_server_offer", "mlkem_mldsa_client_response",
                    "ckks_public_context_distribution",
                }
            )
        elif use_ckks:
            client_upload_serialized_bytes_total = int(round(total_comm * 1024 ** 2))
            aggregate_to_key_owner_serialized_bytes = int(round(decryptor_comm * 1024 ** 2))
            secure_setup_serialized_bytes = 0
        else:
            client_upload_serialized_bytes_total = sum(
                int(item["serialized_bytes"]) for item in plain_upload_receipts
            )
            aggregate_to_key_owner_serialized_bytes = 0
            secure_setup_serialized_bytes = 0
        round_application_serialized_bytes = (
            model_downlink_serialized_bytes_total + client_upload_serialized_bytes_total
            + aggregate_to_key_owner_serialized_bytes + secure_setup_serialized_bytes
        )
        row = {
            **support_stats,
            "resume_count": resume_count,
            "ckks_rekeyed_after_resume": int(use_ckks and resume_count > 0),
            "local_samples_total": total_samples,
            "model_parameter_count": sum(p.numel() for p in model.parameters()),
            "model_downlink_payload_MiB": sum(v.numel() * v.element_size() for v in global_state.values()) * len(selected_clients) / 1024 ** 2,
            "model_downlink_estimate_scope": "tensor_payload_estimate_only",
            "model_downlink_serialized_bytes_per_client": len(model_wire),
            "model_downlink_serialized_bytes_total": model_downlink_serialized_bytes_total,
            "model_downlink_serialized_sha256": model_wire_sha256,
            "model_downlink_serialize_time_s": model_serialize_time_s,
            "client_upload_application_serialized_bytes_total": client_upload_serialized_bytes_total,
            "aggregate_to_key_owner_serialized_bytes": aggregate_to_key_owner_serialized_bytes,
            "secure_setup_application_serialized_bytes": secure_setup_serialized_bytes,
            "round_application_serialized_bytes": round_application_serialized_bytes,
            "communication_scope": "actual_application_serialization_observation; network_not_observed; legacy_payload_estimates_separate",
            "round": rnd,
            "evaluation_split": evaluation_split,
            "weighting_mode": aggregator.weighting_mode if use_ckks else "plaintext",
            "ckks_signed_update_gain": float(agg_info["ckks_signed_update_gain"]) if use_ckks else 1.0,
            "method": method,
            "use_ckks": int(use_ckks),
            "keep_ratio": keep_ratio,
            "dynamic_budget_enabled": int(dynamic_budget_enabled),
            "integer_budget_enabled": int(integer_budget_enabled),
            "mean_requested_keep_ratio": float(np.mean(requested_keep_ratios)) if requested_keep_ratios else keep_ratio,
            "min_requested_keep_ratio": float(np.min(requested_keep_ratios)) if requested_keep_ratios else keep_ratio,
            "max_requested_keep_ratio": float(np.max(requested_keep_ratios)) if requested_keep_ratios else keep_ratio,
            "mean_budget_actual_ratio": float(np.mean(actual_budget_ratios)) if actual_budget_ratios else mean_upload_ratio,
            "mean_residual_pressure": float(np.mean(residual_pressures)) if residual_pressures else 0.0,
            "max_residual_pressure": float(np.max(residual_pressures)) if residual_pressures else 0.0,
            "mean_smoothed_residual_pressure": float(np.mean(smoothed_residual_pressures)) if smoothed_residual_pressures else 0.0,
            "mean_selected_pack_budget": float(np.mean(selected_pack_budgets)) if selected_pack_budgets else 0.0,
            "min_selected_pack_budget": float(np.min(selected_pack_budgets)) if selected_pack_budgets else 0.0,
            "max_selected_pack_budget": float(np.max(selected_pack_budgets)) if selected_pack_budgets else 0.0,
            "fraction_min_pack_budget": float(np.mean([int(x) == integer_budget_min_packs for x in selected_pack_budgets])) if integer_budget_enabled and selected_pack_budgets else 0.0,
            "fraction_base_pack_budget": float(np.mean([int(x) == integer_budget_base_packs for x in selected_pack_budgets])) if integer_budget_enabled and selected_pack_budgets else 0.0,
            "fraction_max_pack_budget": float(np.mean([int(x) == integer_budget_max_packs for x in selected_pack_budgets])) if integer_budget_enabled and selected_pack_budgets else 0.0,
            "budget_actions": ";".join(budget_actions),
            "selected_clients": ",".join(map(str, selected_clients)),
            "test_accuracy": metrics["test_accuracy"],
            "test_loss": metrics["test_loss"],
            "shadow_plaintext_accuracy": (float(shadow_plain_metrics["test_accuracy"]) if shadow_plain_metrics is not None else float("nan")),
            "shadow_plaintext_loss": (float(shadow_plain_metrics["test_loss"]) if shadow_plain_metrics is not None else float("nan")),
            "ckks_minus_plain_shadow_accuracy_pp": ((float(metrics["test_accuracy"]) - float(shadow_plain_metrics["test_accuracy"])) * 100.0 if shadow_plain_metrics is not None else float("nan")),
            "ckks_minus_plain_shadow_loss": (float(metrics["test_loss"]) - float(shadow_plain_metrics["test_loss"]) if shadow_plain_metrics is not None else float("nan")),
            "mean_train_loss": float(np.mean([u.train_loss for u in updates])),
            "mean_upload_ratio": mean_upload_ratio,
            "mean_comm_MB": mean_comm,
            "total_round_comm_MB": total_comm,
            "mean_plain_payload_MB": mean_plain_payload_mb,
            "total_plain_payload_MB": total_plain_payload_mb,
            "ckks_expansion_factor_vs_plain": ckks_expansion_factor,
            "server_to_decryptor_MB": decryptor_comm,
            "mean_sparse_err": float(np.mean(sparse_errs)),
            "mean_ckks_err": ckks_err,
            "ckks_absolute_error_l2": ckks_abs_error_l2,
            "plaintext_aggregate_l2": plaintext_aggregate_l2,
            "decrypted_aggregate_l2": decrypted_aggregate_l2,
            "ckks_noise_to_update_ratio": ckks_noise_to_update_ratio,
            "ckks_update_cosine": ckks_update_cosine,
            "ckks_update_norm_ratio": ckks_update_norm_ratio,
            "ckks_parallel_error_ratio": ckks_parallel_error_ratio,
            "ckks_orthogonal_error_ratio": ckks_orthogonal_error_ratio,
            "ckks_encrypt_time_s": encrypt_time_s,
            "ckks_aggregate_time_s": aggregate_time_s,
            "ckks_decrypt_time_s": decrypt_time_s,
            "ckks_total_time_s": crypto_total_time_s,
            "client_train_time_s": client_train_time_s,
            "sparsify_ef_time_s": sparsify_ef_time_s,
            "plain_upload_serialize_time_s": plain_upload_serialize_time_s,
            "evaluation_time_s": evaluation_time_s,
            "timing_gpu_synchronized": int(round_gpu_synchronized),
            "timing_scope": "host_wall_perf_counter; CUDA synchronized at training/evaluation/round boundaries; CKKS/PQC CPU stages use host timers",
            "round_total_time_s": round_total_time_s,
            "used_real_tenseal": int(used_real_tenseal),
            "server_has_secret_key": int(server_has_secret_key),
            "use_pqc": int(use_pqc),
            "pqc_authenticated": int(pqc_authenticated),
            "pqc_verified_uploads": int(pqc_verified_uploads),
            "pqc_rejected_uploads": int(pqc_rejected_uploads),
            "pqc_round_auth_time_s": float(pqc_round_auth_time_s),
            "pqc_round_auth_overhead_bytes": int(pqc_round_auth_overhead_bytes),
            "mean_residual_norm": float(np.mean(residual_norms)) if residual_norms else 0.0,
            "residual_clipping_enabled": int(residual_clip_factor is not None and method in EF_METHODS),
            "mean_residual_clip_scale": float(np.mean(clip_scales)) if clip_scales else 1.0,
            "fraction_clients_residual_clipped": float(np.mean([s < 1.0 for s in clip_scales])) if clip_scales else 0.0,
            "mean_residual_clip_discarded_l2": float(np.mean(clip_discarded_norms)) if clip_discarded_norms else 0.0,
            "mean_ef_balance_defect_l2": float(np.mean(ef_balance_defects)) if ef_balance_defects else 0.0,
            "max_residual_norm": float(np.max(residual_norms)) if residual_norms else 0.0,
            "mean_adaptive_gamma": float(np.mean(gammas)) if gammas else (residual_decay if method in EF_METHODS else 0.0),
            "mean_local_score": float(np.mean(local_scores)) if local_scores else 0.0,
            "mean_global_score": float(np.mean(global_scores)) if global_scores else 0.0,
            "mean_magnitude_gate": float(np.mean(mag_gates)) if mag_gates else 0.0,
            "global_stability": float(global_stability),
            "mean_gamma_min": float(np.mean(gamma_mins)) if gamma_mins else 0.0,
            "mean_gamma_max": float(np.mean(gamma_maxs)) if gamma_maxs else 0.0,
            "mean_gamma_std": float(np.mean(gamma_stds)) if gamma_stds else 0.0,
            "mean_pack_active_ratio": float(np.mean(pack_active_ratios)) if pack_active_ratios else 0.0,
        }
        if use_scu3:
            transport_record = agg_info["transport_record"]
            row.update(transport_backend="scu3", secure_transport_record_json=json.dumps(transport_record, sort_keys=True, allow_nan=False),
                       communication_scope="actual_application_serialized_model_downlink_upload_aggregate_and_setup; network_not_observed",
                       secure_setup_handshake_bytes=transport_record["handshake_bytes_charged"],
                       secure_setup_context_distribution_bytes=transport_record["context_distribution_bytes_charged"],
                       secure_setup_wall_time_s=transport_record["setup_wall_time_s_charged"],
                       secure_total_application_bytes=int(transport_record["server_metrics"]["upload_bytes_total"])+int(transport_record["server_metrics"]["aggregate_ciphertext_bytes"])+transport_record["handshake_bytes_charged"]+transport_record["context_distribution_bytes_charged"],
                       secure_total_application_bytes_scope="uploads+aggregate+session_handshakes+public_context_distribution; excludes_model_downlink_and_network")
            row["secure_full_round_application_bytes"] = round_application_serialized_bytes
            row["secure_full_round_application_bytes_scope"] = (
                "actual application serialization including model downlink; not network traffic"
            )
        if support_policy is not None:
            row.update(round_support_diagnostics(selected_pack_sets, selected_clients, ranges, pack_size,
                                                 ef.state_dict()["buffers"], support_policy))
        row.update(layer_update_row)
        if defa_coefficient is not None:
            row.update(ef_variant="defa_fl", defa_lambda=defa_coefficient, defa_output="server_model",
                       mean_defa_start_shift_l2=float(np.mean(defa_shift_norms)),
                       max_defa_start_shift_l2=max(defa_shift_norms),
                       defa_shifted_clients=sum(x > 0. for x in defa_shift_norms))
        if sa_pef_coefficient is not None:
            row.update(ef_variant="sa_pef_weighted_fl", sa_pef_alpha=sa_pef_coefficient,
                       sa_pef_carry=1.-sa_pef_coefficient, sa_pef_output="server_model",
                       mean_sa_pef_start_shift_l2=float(np.mean(sa_pef_shift_norms)),
                       max_sa_pef_start_shift_l2=max(sa_pef_shift_norms),
                       sa_pef_shifted_clients=sum(x > 0. for x in sa_pef_shift_norms),
                       mean_sa_pef_balance_defect_l2=float(np.mean(sa_pef_balance_defects)))
        if coordinate_codec is not None:
            row.update(coordinate_codec.diagnostics(ranges, ef.state_dict()["buffers"], selected_clients,
                                                   public_coordinates["protected_parameters"]))
            row["encoded_packs_by_client_json"] = json.dumps(dict(zip(map(str, selected_clients), selected_pack_sets)))
        if public_budget_decision is not None:
            row.update(public_budget_decision)
        if "class_accuracy" in metrics:
            row["validation_class_accuracy_json"] = json.dumps(metrics["class_accuracy"], allow_nan=False)
            row["validation_class_counts_json"] = json.dumps(metrics["class_counts"])
            row["validation_class_correct_json"] = json.dumps(metrics["class_correct"])
        logs.append(row)
        if checkpoint_dir is not None:
            checkpoint_started = perf_counter()
            save_round(checkpoint_path, checkpoint_identity, rnd, global_state, ef,
                       previous_global_update, previous_previous_global_update, rng, logs, resume_count)
            checkpoint_time_s = perf_counter() - checkpoint_started
            row["checkpoint_time_s"] = checkpoint_time_s
            _append_cost_event(cost_ledger_path, {
                "schema": "securefl_cost_event_v1", "event": "checkpoint",
                "created_utc": _utc_now(), "round": int(rnd), "outcome": "committed",
                "run_identity_sha256": canonical_sha256(checkpoint_identity),
                "attempt_id": runtime_attempt_id,
                "timing": {"stage": "checkpoint", "duration_s": checkpoint_time_s,
                           "timer": "perf_counter", "gpu_synchronized": False},
                "scope": "local durable checkpoint write; not communication",
            })
        else:
            row["checkpoint_time_s"] = None
        gamma_text = f" | gamma={row['mean_adaptive_gamma']:.3f}" if method in EF_METHODS else ""
        ckks_text = (
            f" | CKKS-real err={ckks_err:.2e} enc={encrypt_time_s:.2f}s "
            f"agg={aggregate_time_s:.2f}s dec={decrypt_time_s:.2f}s"
            if use_ckks else ""
        )
        comm_label = "CKKS" if use_ckks else "plain"
        pqc_text = (
            f" | PQC-auth={pqc_verified_uploads}/{len(selected_clients)} "
            f"auth={pqc_round_auth_time_s*1000.0:.2f}ms overhead={pqc_round_auth_overhead_bytes/1024.0:.2f}KiB"
            if use_pqc else ""
        )
        expansion_text = (
            f" | expansion={ckks_expansion_factor:.1f}x"
            if use_ckks else ""
        )
        budget_text = (
            f" | budget={row['mean_requested_keep_ratio']:.3f} "
            f"pressure={row['mean_residual_pressure']:.3f} packs={row['mean_selected_pack_budget']:.1f}"
            if dynamic_budget_enabled else
            (f" | pressure={row['mean_residual_pressure']:.3f}/{row['mean_smoothed_residual_pressure']:.3f} "
             f"packs={row['mean_selected_pack_budget']:.1f} "
             f"[{row['min_selected_pack_budget']:.0f}-{row['max_selected_pack_budget']:.0f}]"
             if integer_budget_enabled else
             (f" | schedule-packs={row['mean_selected_pack_budget']:.1f}" if pack_schedule_enabled else ""))
        )
        metric_label = "val-acc" if evaluation_split == "validation" else "acc"
        print(
            f"Round {rnd:03d} | method={method} | {metric_label}={metrics['test_accuracy']:.4f} "
            f"| upload={mean_upload_ratio:.4f} | {comm_label}-comm/client={mean_comm:.3f} MB"
            f"{expansion_text}{budget_text}{gamma_text}{ckks_text}{pqc_text}"
        )

    df = pd.DataFrame(logs)
    if len(df) < rounds:
        print(f"PAUSED AT ROUND BOUNDARY {len(df)}/{rounds}; checkpoint saved", flush=True)
        return df
    if checkpoint_dir is not None:
        final_path = Path(checkpoint_dir) / "model_final.pt"
        temporary = final_path.with_suffix(".pt.tmp")
        torch.save({"model": config["model"]["name"], "num_classes": num_classes,
                    "global_state": global_state, "completed_round": rounds,
                    "identity": checkpoint_identity}, temporary)
        temporary.replace(final_path)
    if validation_size > 0 and bool(research_protocol.get("evaluate_test_at_end", True)):
        model.load_state_dict(global_state, strict=True)
        model.to(device)
        heldout_final = evaluate(model, heldout_test_set, int(config["training"]["batch_size"]), device)
        model.cpu()
        df["heldout_test_accuracy_final"] = np.nan
        df["heldout_test_loss_final"] = np.nan
        if len(df):
            df.loc[df.index[-1], "heldout_test_accuracy_final"] = float(heldout_final["test_accuracy"])
            df.loc[df.index[-1], "heldout_test_loss_final"] = float(heldout_final["test_loss"])
    else:
        df["heldout_test_accuracy_final"] = np.nan
        df["heldout_test_loss_final"] = np.nan
    out_dir = Path(config["logging"].get("result_dir", "./results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_name = config["logging"].get("experiment_name", "experiment")
    dynamic_tag = (
        f"_dbmin{dynamic_budget_min}_dbmax{dynamic_budget_max}_dbtp{dynamic_budget_target_pressure}_dbema{dynamic_budget_ema}_dbwu{dynamic_budget_warmup_rounds}"
        if dynamic_budget_enabled else ""
    )
    integer_tag = (
        f"_ib{integer_budget_min_packs}-{integer_budget_base_packs}-{integer_budget_max_packs}"
        f"_down{integer_budget_down_enter}-{integer_budget_down_exit}"
        f"_up{integer_budget_up_enter}-{integer_budget_up_exit}"
        f"_pema{integer_budget_pressure_ema}_pat{integer_budget_down_patience}_wu{integer_budget_warmup_rounds}"
        if integer_budget_enabled else ""
    )
    schedule_tag = (
        f"_sched{pack_schedule_high_packs}to{pack_schedule_low_packs}_after{pack_schedule_switch_round}"
        if pack_schedule_enabled else ""
    )
    security_tag = "_scu3" if use_scu3 else ("_pqc" if use_pqc else "")
    tag = f"{exp_name}_{method}_kr{keep_ratio}_decay{residual_decay}_clip{residual_clip_factor}_tau{residual_tau}{dynamic_tag}{integer_tag}{schedule_tag}_{'ckks' if use_ckks else 'plain'}{security_tag}"
    if len(str((out_dir / f'{tag}_round_logs.csv').resolve())) >= 240:
        # Legacy descriptive names can exceed Windows path limits. This changes
        # only the duplicate export filename; checkpoint/progress identities stay.
        tag = 'run_' + hashlib.sha256(tag.encode('utf-8')).hexdigest()[:16]
    round_log_path = out_dir / f"{tag}_round_logs.csv"
    summary_path = out_dir / f"{tag}_summary.json"
    df.to_csv(round_log_path, index=False, encoding="utf-8-sig")
    summary = {
        "method": method,
        "use_ckks": bool(use_ckks),
        "keep_ratio": keep_ratio,
        "rounds": rounds,
        "evaluation_split": evaluation_split,
        "weighting_mode": aggregator.weighting_mode if use_ckks else "plaintext",
        "research_validation_size": validation_size,
        "final_acc": float(df["test_accuracy"].iloc[-1]),
        "best_acc": float(df["test_accuracy"].max()),
        "final_heldout_test_acc": (
            float(df["heldout_test_accuracy_final"].dropna().iloc[-1])
            if df["heldout_test_accuracy_final"].notna().any() else None
        ),
        "final_heldout_test_loss": (
            float(df["heldout_test_loss_final"].dropna().iloc[-1])
            if df["heldout_test_loss_final"].notna().any() else None
        ),
        "mean_comm_MB": float(df["mean_comm_MB"].mean()),
        "mean_total_round_comm_MB": float(df["total_round_comm_MB"].mean()),
        "mean_plain_payload_MB": float(df["mean_plain_payload_MB"].mean()),
        "mean_total_plain_payload_MB": float(df["total_plain_payload_MB"].mean()),
        "mean_ckks_expansion_factor_vs_plain": float(df["ckks_expansion_factor_vs_plain"].mean()),
        "mean_ckks_error": float(df["mean_ckks_err"].mean()),
        "mean_ckks_encrypt_time_s": float(df["ckks_encrypt_time_s"].mean()),
        "mean_ckks_aggregate_time_s": float(df["ckks_aggregate_time_s"].mean()),
        "mean_ckks_decrypt_time_s": float(df["ckks_decrypt_time_s"].mean()),
        "mean_ckks_total_time_s": float(df["ckks_total_time_s"].mean()),
        "mean_client_train_time_s": float(df["client_train_time_s"].mean()),
        "mean_sparsify_ef_time_s": float(df["sparsify_ef_time_s"].mean()),
        "mean_evaluation_time_s": float(df["evaluation_time_s"].mean()),
        "mean_checkpoint_time_s": float(df["checkpoint_time_s"].dropna().mean()) if df["checkpoint_time_s"].notna().any() else None,
        "mean_round_total_time_s": float(df["round_total_time_s"].mean()),
        "whole_training_model_downlink_application_bytes": int(df["model_downlink_serialized_bytes_total"].sum()),
        "whole_training_client_upload_application_bytes": int(df["client_upload_application_serialized_bytes_total"].sum()),
        "whole_training_aggregate_to_key_owner_application_bytes": int(df["aggregate_to_key_owner_serialized_bytes"].sum()),
        "whole_training_secure_setup_application_bytes": int(df["secure_setup_application_serialized_bytes"].sum()),
        "whole_training_total_application_bytes": int(df["round_application_serialized_bytes"].sum()),
        "whole_training_application_bytes_scope": "actual application serialization observations; not network traffic",
        "used_real_tenseal": bool(df["used_real_tenseal"].max()),
        "server_has_secret_key": bool(df["server_has_secret_key"].max()),
        "use_pqc": bool(use_pqc),
        "all_ckks_uploads_pqc_authenticated": bool(df["pqc_authenticated"].min()) if use_pqc else False,
        "pqc_total_verified_uploads": int(df["pqc_verified_uploads"].sum()),
        "pqc_total_rejected_uploads": int(df["pqc_rejected_uploads"].sum()),
        "pqc_mean_round_auth_time_s": float(df["pqc_round_auth_time_s"].mean()),
        "pqc_total_round_auth_overhead_bytes": int(df["pqc_round_auth_overhead_bytes"].sum()),
        "pqc_handshake_clients": int(pqc_handshake_stats.clients) if pqc_handshake_stats else 0,
        "pqc_handshake_wire_bytes_total": int(pqc_handshake_stats.handshake_wire_bytes_total) if pqc_handshake_stats else 0,
        "pqc_mean_handshake_wire_bytes": float(pqc_handshake_stats.mean_handshake_wire_bytes) if pqc_handshake_stats else 0.0,
        "pqc_mean_handshake_time_s": float(pqc_handshake_stats.mean_handshake_time_s) if pqc_handshake_stats else 0.0,
        "pqc_identity_setup_time_s": float(pqc_handshake_stats.identity_setup_time_s) if pqc_handshake_stats else 0.0,
        "mean_upload_ratio": float(df["mean_upload_ratio"].mean()),
        "dynamic_budget_enabled": bool(dynamic_budget_enabled),
        "integer_budget_enabled": bool(integer_budget_enabled),
        "pack_schedule_enabled": bool(pack_schedule_enabled),
        "mean_requested_keep_ratio": float(df["mean_requested_keep_ratio"].mean()),
        "mean_budget_actual_ratio": float(df["mean_budget_actual_ratio"].mean()),
        "mean_residual_pressure": float(df["mean_residual_pressure"].mean()),
        "max_residual_pressure": float(df["max_residual_pressure"].max()),
        "mean_smoothed_residual_pressure": float(df["mean_smoothed_residual_pressure"].mean()),
        "mean_selected_pack_budget": float(df["mean_selected_pack_budget"].mean()),
        "min_selected_pack_budget": float(df["min_selected_pack_budget"].min()),
        "max_selected_pack_budget": float(df["max_selected_pack_budget"].max()),
        "total_communication_MB": float(df["total_round_comm_MB"].sum()),
        "dynamic_budget_min": dynamic_budget_min if dynamic_budget_enabled else keep_ratio,
        "dynamic_budget_max": dynamic_budget_max if dynamic_budget_enabled else keep_ratio,
        "dynamic_budget_target_pressure": dynamic_budget_target_pressure if dynamic_budget_enabled else 0.0,
        "dynamic_budget_ema": dynamic_budget_ema if dynamic_budget_enabled else 0.0,
        "dynamic_budget_warmup_rounds": dynamic_budget_warmup_rounds if dynamic_budget_enabled else 0,
        "integer_budget_min_packs": integer_budget_min_packs if integer_budget_enabled else 0,
        "integer_budget_base_packs": integer_budget_base_packs if integer_budget_enabled else 0,
        "integer_budget_max_packs": integer_budget_max_packs if integer_budget_enabled else 0,
        "integer_budget_down_enter": integer_budget_down_enter if integer_budget_enabled else 0.0,
        "integer_budget_down_exit": integer_budget_down_exit if integer_budget_enabled else 0.0,
        "integer_budget_up_enter": integer_budget_up_enter if integer_budget_enabled else 0.0,
        "integer_budget_up_exit": integer_budget_up_exit if integer_budget_enabled else 0.0,
        "integer_budget_pressure_ema": integer_budget_pressure_ema if integer_budget_enabled else 0.0,
        "integer_budget_down_patience": integer_budget_down_patience if integer_budget_enabled else 0,
        "integer_budget_warmup_rounds": integer_budget_warmup_rounds if integer_budget_enabled else 0,
        "pack_schedule_switch_round": pack_schedule_switch_round if pack_schedule_enabled else 0,
        "pack_schedule_high_packs": pack_schedule_high_packs if pack_schedule_enabled else 0,
        "pack_schedule_low_packs": pack_schedule_low_packs if pack_schedule_enabled else 0,
        "mean_fraction_min_pack_budget": float(df["fraction_min_pack_budget"].mean()) if integer_budget_enabled else 0.0,
        "mean_fraction_base_pack_budget": float(df["fraction_base_pack_budget"].mean()) if integer_budget_enabled else 0.0,
        "mean_fraction_max_pack_budget": float(df["fraction_max_pack_budget"].mean()) if integer_budget_enabled else 0.0,
        "mean_adaptive_gamma_last5": float(df["mean_adaptive_gamma"].tail(5).mean()),
        "mean_global_stability_last5": float(df["global_stability"].tail(5).mean()),
    }
    if use_scu3:
        summary.update(transport_backend="scu3", research_scu3_identity=checkpoint_identity,
                       security_acceptance="pending_teammate_adapter_fixes_and_system_acceptance",
                       secure_total_application_bytes=int(df["secure_total_application_bytes"].sum()),
                       secure_setup_handshake_bytes=int(df["secure_setup_handshake_bytes"].sum()),
                       secure_setup_context_distribution_bytes=int(df["secure_setup_context_distribution_bytes"].sum()),
                       secure_total_application_bytes_scope="uploads+aggregate+session_handshakes+public_context_distribution; excludes_model_downlink_and_network",
                       secure_full_training_application_bytes=int(df["secure_full_round_application_bytes"].sum()),
                       secure_full_training_application_bytes_scope="includes actual serialized model downlink; not network traffic",
                       pqc_handshake_stats_scope="current_process_setup_only; use_per_round_setup_charges_for_resumed_total")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    df.attrs["securefl_artifacts"] = {
        "tag": tag,
        "round_log_csv": str(round_log_path.resolve()),
        "summary_json": str(summary_path.resolve()),
        "cost_ledger_jsonl": str(cost_ledger_path.resolve()) if cost_ledger_path is not None else None,
    }
    return df
