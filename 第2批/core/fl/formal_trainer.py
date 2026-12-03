from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import hashlib
import io
import json
import os
import random
import time
import numpy as np
import pandas as pd
import torch

from data import load_dataset, get_targets, make_subset, dirichlet_partition, iid_partition
from models import build_model
from utils.seed import set_seed
from utils.flatten import clone_state_dict, add_vector_delta_to_state, layer_slices, weighted_average_vectors, state_dict_to_vector
from sparsification import select_global_topk_packs, select_balanced_layer_aware_packs, apply_pack_mask, StableErrorFeedback, num_packs
from sparsification.pack_topk import sparsification_error, split_pack_ranges
from crypto import (
    CKKSKeyOwner,
    CKKSParameters,
    establish_authenticated_secure_aggregation,
)
from .client import FLClient
from .metrics import evaluate
from crypto.support_audit import audit_pack_support
from utils.numerical_guard import check_finite
from utils.checkpoint_validation import validate_formal_checkpoint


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
EF_METHODS = {"balanced_ef"} | ADAPTIVE_EF_METHODS


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def _atomic_torch_save(payload: Dict[str, object], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _torch_wire_size(payload: object) -> int:
    """Reference wire size using the exact PyTorch serialization used by artifacts."""

    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return int(buffer.tell())


def _source_sha256() -> str:
    """Hash executable Python sources so a changed checkout cannot reuse state."""
    root = Path(__file__).resolve().parents[1]
    ignored = {"results", "datasets", "__pycache__", ".git", ".pytest_cache"}
    digest = hashlib.sha256(b"securefl-python-source/v1\0")
    paths = [
        path for path in root.rglob("*.py")
        if not any(part in ignored or part.startswith(".pytest") for part in path.relative_to(root).parts)
    ]
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _data_split_sha256(labels: np.ndarray, partitions: Dict[int, List[int]]) -> str:
    """Bind the exact label sequence and per-client sample-index assignment."""
    digest = hashlib.sha256(b"securefl-data-split/v1\0")
    label_values = np.asarray(labels, dtype=np.int64).reshape(-1)
    digest.update(label_values.astype(">i8", copy=False).tobytes())
    for client_id in sorted(int(value) for value in partitions):
        indices = np.asarray(partitions[client_id], dtype=np.int64).reshape(-1)
        digest.update(int(client_id).to_bytes(8, "big", signed=False))
        digest.update(len(indices).to_bytes(8, "big", signed=False))
        digest.update(indices.astype(">i8", copy=False).tobytes())
    return digest.hexdigest()


def _validate_checkpoint_identity(actual: object, expected: Dict[str, object]) -> None:
    if not isinstance(actual, dict):
        raise ValueError("Checkpoint identity is missing or malformed")
    if actual == expected:
        return
    critical = (
        "source_sha256",
        "effective_config_sha256",
        "data_split_sha256",
        "secure_protocol",
    )
    changed = [name for name in critical if actual.get(name) != expected.get(name)]
    detail = ", ".join(changed) if changed else "effective experiment fields"
    raise ValueError(f"Checkpoint identity mismatch: {detail}")


def _select_clients(num_clients: int, fraction: float, rng: np.random.Generator) -> List[int]:
    k = max(1, int(round(num_clients * fraction)))
    return sorted(rng.choice(np.arange(num_clients), size=k, replace=False).tolist())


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


def _method_to_ef_mode(method: str) -> str:
    if method == "balanced_ef":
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

    if method == "fedavg":
        selected = list(range(num_packs(raw_vec.numel(), pack_size)))
        sparse_vec = raw_vec
    elif method == "global_topk":
        selected = select_global_topk_packs(working_vec, pack_size, keep_ratio)
        sparse_vec = apply_pack_mask(working_vec, selected, pack_size)
    elif method in {"balanced"} | EF_METHODS:
        selected = select_balanced_layer_aware_packs(working_vec, layer_ranges, pack_size, keep_ratio)
        sparse_vec = apply_pack_mask(working_vec, selected, pack_size)
    else:
        raise ValueError(f"Unsupported method: {method}")

    if method in EF_METHODS:
        residual = ef.update(client_id, raw_vec, working_vec, sparse_vec)
        residual_norm = float(torch.linalg.vector_norm(residual, ord=2).item())
        ef_stats = ef.last_stats(client_id)

    return selected, sparse_vec, sparsification_error(working_vec, sparse_vec), residual_norm, ef_stats


def run_formal_experiment(
    config: Dict,
    method: str = "fedavg",
    keep_ratio: float = None,
    rounds: int = None,
    use_ckks: bool = False,
    residual_decay: float = None,
    residual_clip_factor: float = None,
    residual_tau: float = None,
    resume: bool = False,
    expected_resume_cohorts: Optional[Sequence[Sequence[int]]] = None,
) -> pd.DataFrame:
    unsupported = [key for key in ("public_coordinates", "defa_fl", "sa_pef", "research_protocol")
                   if config.get(key) is not None]
    if unsupported:
        raise ValueError("Formal system runner does not implement " + ", ".join(unsupported)
                         + "; use fl.run_experiment for the research protocol")
    normalized_expected_cohorts: Optional[List[List[int]]] = None
    if expected_resume_cohorts is not None:
        normalized_expected_cohorts = []
        for round_index, raw_cohort in enumerate(expected_resume_cohorts, start=1):
            if isinstance(raw_cohort, (str, bytes)):
                raise ValueError(f"Expected resume cohort {round_index} must be a sequence of client IDs")
            cohort = list(raw_cohort)
            if any(isinstance(client_id, bool) or not isinstance(client_id, int) for client_id in cohort):
                raise ValueError(f"Expected resume cohort {round_index} must contain integer client IDs")
            if cohort != sorted(set(cohort)) or any(client_id < 0 for client_id in cohort):
                raise ValueError(f"Expected resume cohort {round_index} is not canonical")
            normalized_expected_cohorts.append(cohort)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = resolve_device(config["training"].get("device", "auto"))

    train_set, test_set, num_classes = load_dataset(config["dataset"]["name"], config["dataset"]["data_dir"])
    max_train_samples = config["dataset"].get("max_train_samples")
    max_test_samples = config["dataset"].get("max_test_samples")
    if max_train_samples is not None:
        train_set = make_subset(train_set, range(min(int(max_train_samples), len(train_set))))
    if max_test_samples is not None:
        test_set = make_subset(test_set, range(min(int(max_test_samples), len(test_set))))
    labels = get_targets(train_set).numpy()
    partition_name = str(config["dataset"].get("partition", "dirichlet")).lower()
    if partition_name == "iid":
        partitions = iid_partition(labels, int(config["dataset"]["num_clients"]), seed=seed)
    elif partition_name == "dirichlet":
        partitions = dirichlet_partition(
            labels,
            int(config["dataset"]["num_clients"]),
            float(config["dataset"].get("noniid_alpha", 0.5)),
            seed=seed,
            min_size=int(config["dataset"].get("partition_min_size", 10)),
        )
    else:
        raise ValueError(f"Unsupported data partition: {partition_name}")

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
    residual_tau = float(residual_tau if residual_tau is not None else config["sparsification"].get("residual_tau", 1.0))
    ef = StableErrorFeedback(residual_decay, residual_clip_factor, tau=residual_tau)

    out_dir = Path(config["logging"].get("result_dir", "./results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_name = config["logging"].get("experiment_name", "experiment")
    tag = f"{exp_name}_{method}_kr{keep_ratio}_decay{residual_decay}_clip{residual_clip_factor}_tau{residual_tau}_{'ckks' if use_ckks else 'plain'}"
    log_path = out_dir / f"{tag}_round_logs.csv"
    checkpoint_path = out_dir / f"{tag}_checkpoint.pt"
    summary_path = out_dir / f"{tag}_summary.json"
    checkpoint_identity = {
        "seed": seed,
        "dataset": config["dataset"]["name"],
        "model": config["model"]["name"],
        "num_clients": int(config["dataset"]["num_clients"]),
        "max_train_samples": config["dataset"].get("max_train_samples"),
        "max_test_samples": config["dataset"].get("max_test_samples"),
        "partition": partition_name,
        "noniid_alpha": float(config["dataset"].get("noniid_alpha", 0.5)),
        "partition_min_size": int(config["dataset"].get("partition_min_size", 10)),
        "client_fraction": float(config["training"].get("client_fraction", 0.5)),
        "local_epochs": int(config["training"]["local_epochs"]),
        "batch_size": int(config["training"]["batch_size"]),
        "learning_rate": float(config["training"]["lr"]),
        "method": method,
        "keep_ratio": keep_ratio,
        "pack_size": pack_size,
        "use_ckks": bool(use_ckks),
        "residual_decay": residual_decay,
        "residual_clip_factor": residual_clip_factor,
        "residual_tau": residual_tau,
        "secure_protocol": "ML-DSA-65/ML-KEM-768/HKDF-SHA256/AES-256-GCM/CKKS-v2",
        "source_sha256": _source_sha256(),
        "data_split_sha256": _data_split_sha256(labels, partitions),
        "ckks": {
            "poly_modulus_degree": int(config.get("ckks", {}).get("poly_modulus_degree", 8192)),
            "global_scale": float(config.get("ckks", {}).get("global_scale", 2 ** 40)),
            "coeff_mod_bit_sizes": list(config.get("ckks", {}).get("coeff_mod_bit_sizes", [60, 40, 40, 60])),
        } if use_ckks else None,
    }
    effective_identity = {
        key: value for key, value in checkpoint_identity.items()
        if key not in {"source_sha256", "data_split_sha256"}
    }
    checkpoint_identity["effective_config_sha256"] = hashlib.sha256(
        json.dumps(
            effective_identity,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    secure_server = None
    secure_clients = {}
    ckks_key_owner = None
    ckks_setup_ms = 0.0
    mlkem_keygen_ms = 0.0
    pqc_identity_setup_ms = 0.0
    pqc_handshake_wire_bytes_total = 0
    pqc_mean_handshake_wire_bytes = 0.0
    pqc_mean_handshake_time_ms = 0.0
    ckks_public_context_bytes = 0
    ckks_public_context_distribution_bytes = 0
    if use_ckks:
        ckks_parameters = CKKSParameters(
            poly_modulus_degree=int(config.get("ckks", {}).get("poly_modulus_degree", 8192)),
            global_scale=float(config.get("ckks", {}).get("global_scale", 2 ** 40)),
            coeff_mod_bit_sizes=tuple(config.get("ckks", {}).get("coeff_mod_bit_sizes", [60, 40, 40, 60])),
        )
        started = time.perf_counter_ns()
        ckks_key_owner = CKKSKeyOwner(ckks_parameters)
        public_context = ckks_key_owner.public_context_bytes()
        ckks_public_context_bytes = len(public_context)
        # Logical setup distribution: one public context to the aggregator and
        # one to every registered client. It is charged once per process/session
        # establishment, including a crash recovery that creates fresh sessions.
        ckks_public_context_distribution_bytes = ckks_public_context_bytes * (len(clients) + 1)
        ckks_setup_ms = (time.perf_counter_ns() - started) / 1e6

        secure_server, secure_clients, pqc_stats = establish_authenticated_secure_aggregation(
            [client.client_id for client in clients],
            public_context,
            pack_size=pack_size,
            ckks_parameters=ckks_parameters,
        )
        pqc_identity_setup_ms = float(pqc_stats.identity_setup_time_s * 1000.0)
        pqc_handshake_wire_bytes_total = int(pqc_stats.handshake_wire_bytes_total)
        pqc_mean_handshake_wire_bytes = float(pqc_stats.mean_handshake_wire_bytes)
        pqc_mean_handshake_time_ms = float(pqc_stats.mean_handshake_time_s * 1000.0)

    previous_global_update: Optional[torch.Tensor] = None
    previous_previous_global_update: Optional[torch.Tensor] = None

    logs = []
    start_round = 1
    if resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        completed_round = checkpoint.get("completed_round") if isinstance(checkpoint, dict) else None
        if not log_path.exists():
            raise ValueError("Checkpoint exists but its round log is missing")
        existing = pd.read_csv(log_path, dtype={"selected_clients": "string"})
        if not isinstance(completed_round, int) or isinstance(completed_round, bool):
            raise ValueError("Checkpoint completed round is invalid")
        existing = existing[existing["round"] <= completed_round].copy()
        if (
            existing.empty
            or [int(value) for value in existing["round"].tolist()] != list(range(1, completed_round + 1))
        ):
            raise ValueError("Checkpoint and round log are inconsistent")
        observed_clients: set[int] = set()
        observed_cohorts: list[list[int]] = []
        for raw in existing["selected_clients"].tolist():
            if not isinstance(raw, str) or not raw:
                raise ValueError("Formal round log has a missing client calendar")
            tokens = raw.split(",")
            try:
                cohort = [int(token) for token in tokens]
            except ValueError as exc:
                raise ValueError("Formal round log client calendar must contain integer IDs") from exc
            if cohort != sorted(set(cohort)) or any(str(cid) != token or cid < 0 for cid, token in zip(cohort, tokens)):
                raise ValueError("Formal round log client calendar is not canonical")
            observed_clients.update(cohort)
            observed_cohorts.append(cohort)
        if (
            normalized_expected_cohorts is not None
            and observed_cohorts != normalized_expected_cohorts[:completed_round]
        ):
            raise ValueError("Formal round log differs from the independently expected calendar")
        # Validate every restorable field on isolated probe objects before any
        # model, EF, or process-wide RNG state is mutated.
        validate_formal_checkpoint(
            checkpoint,
            label="formal resume",
            expected_identity=checkpoint_identity,
            expected_model_state=global_state,
            allowed_client_ids={client.client_id for client in clients},
            expected_cuda_device_count=(torch.cuda.device_count() if torch.cuda.is_available() else 0),
            expected_client_rng=rng,
            required_client_ids=observed_clients,
            require_ef_state=method in EF_METHODS,
            expected_completed_round=completed_round,
        )
        if completed_round > rounds:
            raise ValueError(
                f"Checkpoint already completed round {completed_round}, beyond target {rounds}"
            )
        global_state = clone_state_dict(checkpoint["global_state"])
        ef.load_state_dict(checkpoint["error_feedback"])
        previous_global_update = checkpoint.get("previous_global_update")
        previous_previous_global_update = checkpoint.get("previous_previous_global_update")
        rng.bit_generator.state = checkpoint["client_rng_state"]
        random.setstate(checkpoint["python_random_state"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        logs = existing.to_dict("records")
        start_round = completed_round + 1
        print(f"Resuming {tag} from round {start_round} (completed={completed_round})")
    elif resume and log_path.exists():
        raise ValueError("Round log exists without a checkpoint; refusing an unsafe resume")

    for rnd in range(start_round, rounds + 1):
        round_started = time.perf_counter_ns()
        global_stability = max(0.0, _safe_cosine(previous_global_update, previous_previous_global_update))

        selected_clients = _select_clients(len(clients), float(config["training"].get("client_fraction", 0.5)), rng)
        updates = []
        local_train_times_ms = []
        for cid in selected_clients:
            started = time.perf_counter_ns()
            updates.append(clients[cid].local_train(global_state))
            local_train_times_ms.append((time.perf_counter_ns() - started) / 1e6)
        check_finite(rnd, "local_updates",
                     tensors=[(str(u.client_id), u.vector) for u in updates],
                     scalars=[(str(u.client_id), u.train_loss) for u in updates])
        total_samples = sum(u.num_samples for u in updates)
        weights = [u.num_samples / total_samples for u in updates]

        selected_pack_sets, sparse_vectors, sparse_errs, residual_norms = [], [], [], []
        gammas, local_scores, global_scores, mag_gates = [], [], [], []
        gamma_mins, gamma_maxs, gamma_stds, pack_active_ratios = [], [], [], []
        sparsify_times_ms = []
        for update in updates:
            started = time.perf_counter_ns()
            selected, sparse_vec, err, res_norm, ef_stats = _select_sparse_update(
                method,
                update.vector,
                global_state,
                ranges,
                pack_size,
                keep_ratio,
                ef,
                update.client_id,
                previous_global_update=previous_global_update,
                global_stability=global_stability,
                round_idx=rnd,
            )
            sparsify_times_ms.append((time.perf_counter_ns() - started) / 1e6)
            selected_pack_sets.append(selected)
            sparse_vectors.append(sparse_vec)
            sparse_errs.append(err)
            residual_norms.append(res_norm)
            if ef_stats:
                gammas.append(float(ef_stats.get("gamma", 0.0)))
                local_scores.append(float(ef_stats.get("local_score", 0.0)))
                global_scores.append(float(ef_stats.get("global_score", 0.0)))
                mag_gates.append(float(ef_stats.get("magnitude_gate", 0.0)))
                gamma_mins.append(float(ef_stats.get("gamma_min", ef_stats.get("gamma", 0.0))))
                gamma_maxs.append(float(ef_stats.get("gamma_max", ef_stats.get("gamma", 0.0))))
                gamma_stds.append(float(ef_stats.get("gamma_std", 0.0)))
                pack_active_ratios.append(float(ef_stats.get("pack_active_ratio", 0.0)))

        check_finite(rnd, "compression",
                     tensors=[(str(i), v) for i, v in enumerate(sparse_vectors)]
                             + [("residual_" + str(i), v) for i, v in ef.state_dict()["buffers"].items()])
        support = audit_pack_support(selected_pack_sets, sparse_vectors[0].numel(), pack_size)
        if use_ckks:
            uploads = []
            client_crypto_metrics = []
            for update, weight, selected, sparse_vec in zip(
                updates, weights, selected_pack_sets, sparse_vectors
            ):
                upload, crypto_metrics = secure_clients[update.client_id].prepare_upload(
                    sparse_vec.numpy(),
                    round_id=rnd,
                    weight=weight,
                    selected_pack_indices=selected,
                )
                uploads.append(upload)
                client_crypto_metrics.append(crypto_metrics)

            encrypted_aggregate, server_crypto_metrics = secure_server.aggregate_round(uploads, rnd)
            started = time.perf_counter_ns()
            recovered = ckks_key_owner.decrypt(encrypted_aggregate)
            ckks_decrypt_ms = (time.perf_counter_ns() - started) / 1e6
            agg_vec = torch.from_numpy(recovered).float()
            plaintext_reference = weighted_average_vectors(sparse_vectors, weights)
            reference_norm = torch.linalg.vector_norm(plaintext_reference, ord=2).item()
            ckks_err = float(
                torch.linalg.vector_norm(agg_vec - plaintext_reference, ord=2).item()
                / max(reference_norm, 1e-12)
            )
            mean_comm = (
                server_crypto_metrics["upload_bytes_total"]
                / max(len(uploads), 1)
                / (1024.0 * 1024.0)
            )
            client_upload_bytes_total = int(server_crypto_metrics["upload_bytes_total"])
            ckks_ciphertext_bytes_total = int(sum(m["ckks_ciphertext_bytes"] for m in client_crypto_metrics))
            transport_header_bytes_total = int(sum(m["transport_header_bytes"] for m in client_crypto_metrics))
            aead_nonce_bytes_total = int(sum(m["aead_nonce_bytes"] for m in client_crypto_metrics))
            aead_tag_bytes_total = int(sum(m["aead_tag_bytes"] for m in client_crypto_metrics))
            aead_aad_bytes_total_not_on_wire = int(
                sum(m["aead_aad_bytes_not_on_wire"] for m in client_crypto_metrics)
            )
            aggregate_to_key_owner_bytes_total = int(server_crypto_metrics["aggregate_ciphertext_bytes"])
            mean_upload_ratio = float(np.mean([len(s) for s in selected_pack_sets])) / max(num_packs(agg_vec.numel(), pack_size), 1)
            mean_ckks_encrypt_ms = float(np.mean([m["ckks_encrypt_ms"] for m in client_crypto_metrics]))
            mean_kem_encaps_ms = float(np.mean([m["kem_encaps_ms"] for m in client_crypto_metrics]))
            mean_aead_encrypt_ms = float(np.mean([m["aead_encrypt_ms"] for m in client_crypto_metrics]))
            kem_decaps_ms = float(server_crypto_metrics["kem_decaps_ms"])
            aead_decrypt_ms = float(server_crypto_metrics["aead_decrypt_ms"])
            ckks_aggregate_ms = float(server_crypto_metrics["ckks_aggregate_ms"])
        else:
            agg_vec = weighted_average_vectors(sparse_vectors, weights)
            mean_upload_ratio = float(np.mean([len(s) for s in selected_pack_sets])) / max(num_packs(agg_vec.numel(), pack_size), 1)
            pack_ranges = split_pack_ranges(agg_vec.numel(), pack_size)
            plaintext_upload_bytes = [
                sum((pack_ranges[index][1] - pack_ranges[index][0]) * sparse_vec.element_size() + 4 for index in selected)
                for sparse_vec, selected in zip(sparse_vectors, selected_pack_sets)
            ]
            mean_comm = float(np.mean(plaintext_upload_bytes)) / (1024.0 * 1024.0)
            client_upload_bytes_total = int(sum(plaintext_upload_bytes))
            ckks_ciphertext_bytes_total = 0
            transport_header_bytes_total = 0
            aead_nonce_bytes_total = 0
            aead_tag_bytes_total = 0
            aead_aad_bytes_total_not_on_wire = 0
            aggregate_to_key_owner_bytes_total = 0
            ckks_err = 0.0
            mean_ckks_encrypt_ms = 0.0
            mean_kem_encaps_ms = 0.0
            mean_aead_encrypt_ms = 0.0
            kem_decaps_ms = 0.0
            aead_decrypt_ms = 0.0
            ckks_aggregate_ms = 0.0
            ckks_decrypt_ms = 0.0

        model_downlink_bytes_per_client = _torch_wire_size(global_state)
        model_downlink_bytes_total = model_downlink_bytes_per_client * len(selected_clients)
        setup_handshake_bytes_charged = pqc_handshake_wire_bytes_total if rnd == start_round else 0
        setup_ckks_context_bytes_charged = (
            ckks_public_context_distribution_bytes if rnd == start_round else 0
        )
        round_wire_bytes_total = (
            model_downlink_bytes_total
            + client_upload_bytes_total
            + aggregate_to_key_owner_bytes_total
            + setup_handshake_bytes_charged
            + setup_ckks_context_bytes_charged
        )
        initialization_wire_bytes = setup_handshake_bytes_charged + setup_ckks_context_bytes_charged
        steady_state_wire_bytes = round_wire_bytes_total - initialization_wire_bytes

        previous_previous_global_update = previous_global_update
        previous_global_update = agg_vec.detach().cpu().float().clone()

        check_finite(rnd, "aggregate", tensors=[("aggregate", agg_vec)])
        global_state = add_vector_delta_to_state(global_state, agg_vec)
        check_finite(rnd, "global_state", tensors=list(global_state.items()))
        model.load_state_dict(global_state, strict=True)
        model.to(device)
        metrics = evaluate(model, test_set, int(config["training"]["batch_size"]), device)
        check_finite(rnd, "evaluation", scalars=list(metrics.items()))
        model.cpu()
        round_total_ms = (time.perf_counter_ns() - round_started) / 1e6

        row = {
            **{key: value for key, value in support.items() if key != "support_contributor_histogram"},
            "support_contributor_histogram_json": json.dumps(support["support_contributor_histogram"], sort_keys=True),
            "selected_packs_by_client_json": json.dumps(dict(zip(map(str, selected_clients), selected_pack_sets)), sort_keys=True),
            "client_pack_count_total": sum(map(len, selected_pack_sets)),
            "aggregate_pack_count": int(server_crypto_metrics["aggregate_pack_count"]) if use_ckks else 0,
            "evaluation_role": "historical_test_exploration",
            "round": rnd,
            "method": method,
            "use_ckks": int(use_ckks),
            "keep_ratio": keep_ratio,
            "selected_clients": ",".join(map(str, selected_clients)),
            "test_accuracy": metrics["test_accuracy"],
            "test_loss": metrics["test_loss"],
            "mean_train_loss": float(np.mean([u.train_loss for u in updates])),
            "mean_local_train_ms": float(np.mean(local_train_times_ms)),
            "mean_sparsify_ms": float(np.mean(sparsify_times_ms)),
            "round_total_ms": round_total_ms,
            "mean_upload_ratio": mean_upload_ratio,
            "mean_comm_MB": mean_comm,
            "mean_client_upload_MiB": mean_comm,
            "client_upload_bytes_total": client_upload_bytes_total,
            "ckks_ciphertext_bytes_total": ckks_ciphertext_bytes_total,
            "transport_header_bytes_total": transport_header_bytes_total,
            "aead_nonce_bytes_total": aead_nonce_bytes_total,
            "aead_tag_bytes_total": aead_tag_bytes_total,
            "aead_aad_bytes_total_not_on_wire": aead_aad_bytes_total_not_on_wire,
            "model_downlink_bytes_per_client": model_downlink_bytes_per_client,
            "model_downlink_bytes_total": model_downlink_bytes_total,
            "aggregate_to_key_owner_bytes_total": aggregate_to_key_owner_bytes_total,
            "setup_handshake_bytes_charged": setup_handshake_bytes_charged,
            "setup_ckks_context_bytes_charged": setup_ckks_context_bytes_charged,
            "round_wire_bytes_total": round_wire_bytes_total,
            "round_wire_MiB_total": round_wire_bytes_total / (1024.0 * 1024.0),
            "initialization_wire_bytes_charged": initialization_wire_bytes,
            "initialization_wire_MiB_charged": initialization_wire_bytes / (1024.0 * 1024.0),
            "steady_state_wire_bytes": steady_state_wire_bytes,
            "steady_state_wire_MiB": steady_state_wire_bytes / (1024.0 * 1024.0),
            "round_wire_MiB_per_participating_client_equivalent": (
                round_wire_bytes_total / max(len(selected_clients), 1) / (1024.0 * 1024.0)
            ),
            "mean_sparse_err": float(np.mean(sparse_errs)),
            "mean_ckks_err": ckks_err,
            "ckks_setup_ms": ckks_setup_ms,
            "mlkem_keygen_ms": mlkem_keygen_ms,
            "pqc_identity_setup_ms": pqc_identity_setup_ms,
            "pqc_handshake_wire_bytes_total": pqc_handshake_wire_bytes_total,
            "pqc_mean_handshake_wire_bytes": pqc_mean_handshake_wire_bytes,
            "pqc_mean_handshake_time_ms": pqc_mean_handshake_time_ms,
            "pqc_authenticated_uploads": len(uploads) if use_ckks else 0,
            "mean_ckks_encrypt_ms": mean_ckks_encrypt_ms,
            "mean_kem_encaps_ms": mean_kem_encaps_ms,
            "mean_aead_encrypt_ms": mean_aead_encrypt_ms,
            "kem_decaps_ms": kem_decaps_ms,
            "aead_decrypt_ms": aead_decrypt_ms,
            "ckks_aggregate_ms": ckks_aggregate_ms,
            "ckks_decrypt_ms": ckks_decrypt_ms,
            "mean_residual_norm": float(np.mean(residual_norms)) if residual_norms else 0.0,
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
        logs.append(row)
        current_frame = pd.DataFrame(logs)
        _atomic_write_csv(current_frame, log_path)
        _atomic_torch_save(
            {
                "version": 1,
                "identity": checkpoint_identity,
                "completed_round": rnd,
                "global_state": clone_state_dict(global_state),
                "error_feedback": ef.state_dict(),
                "previous_global_update": previous_global_update,
                "previous_previous_global_update": previous_previous_global_update,
                "client_rng_state": rng.bit_generator.state,
                "python_random_state": random.getstate(),
                "numpy_random_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            checkpoint_path,
        )
        fault = config.get("_fault_injection", {})
        if int(fault.get("pause_after_checkpoint_round", -1)) == rnd:
            marker_path = Path(fault["marker_path"])
            marker_path.parent.mkdir(parents=True, exist_ok=True)
            marker_temporary = marker_path.with_suffix(marker_path.suffix + ".tmp")
            marker_temporary.write_text(
                json.dumps({
                    "round": rnd,
                    "checkpoint": str(checkpoint_path),
                    "pid": os.getpid(),
                }, indent=2),
                encoding="utf-8",
            )
            os.replace(marker_temporary, marker_path)
            print(f"Fault-injection checkpoint barrier reached at round {rnd}", flush=True)
            time.sleep(float(fault.get("pause_seconds", 300.0)))
        gamma_text = f" | gamma={row['mean_adaptive_gamma']:.3f}" if method in EF_METHODS else ""
        print(f"Round {rnd:03d} | method={method} | acc={metrics['test_accuracy']:.4f} | upload={mean_upload_ratio:.4f} | comm={mean_comm:.2f} MB{gamma_text}")

    df = pd.DataFrame(logs)
    _atomic_write_csv(df, log_path)
    summary = {
        "method": method,
        "use_ckks": bool(use_ckks),
        "keep_ratio": keep_ratio,
        "rounds": int(len(df)),
        "target_rounds": rounds,
        "checkpoint": str(checkpoint_path),
        "final_acc": float(df["test_accuracy"].iloc[-1]),
        "best_acc": float(df["test_accuracy"].max()),
        "mean_comm_MB": float(df["mean_comm_MB"].mean()),
        "communication_accounting_version": 1,
        "communication_accounting_policy": {
            "wire_unit": "MiB (2^20 bytes)",
            "included": [
                "serialized model downlink to each participating client",
                "serialized client upload including CKKS and AES-GCM transport overhead",
                "ML-DSA/ML-KEM authenticated handshake on each process/session establishment",
                "CKKS public context distribution to aggregator and registered clients",
                "serialized aggregate ciphertext from aggregator to key owner",
            ],
            "authenticated_not_on_wire": "AES-GCM AAD bytes are logged separately and excluded from wire totals",
            "excluded": ["checkpoint writes", "CSV/JSON logs", "local control flow"],
        },
        "mean_client_upload_MiB": float(df["mean_client_upload_MiB"].mean()),
        "mean_model_downlink_MiB_per_client": float(
            (df["model_downlink_bytes_per_client"] / (1024.0 * 1024.0)).mean()
        ),
        "mean_round_model_downlink_MiB": float(
            (df["model_downlink_bytes_total"] / (1024.0 * 1024.0)).mean()
        ),
        "mean_round_aggregate_to_key_owner_MiB": float(
            (df["aggregate_to_key_owner_bytes_total"] / (1024.0 * 1024.0)).mean()
        ),
        "mean_round_wire_MiB_total": float(df["round_wire_MiB_total"].mean()),
        "mean_round_steady_state_wire_MiB": float(df["steady_state_wire_MiB"].mean()),
        "whole_training_wire_MiB_total": float(df["round_wire_MiB_total"].sum()),
        "whole_training_initialization_wire_MiB": float(
            df["initialization_wire_MiB_charged"].sum()
        ),
        "whole_training_steady_state_wire_MiB": float(df["steady_state_wire_MiB"].sum()),
        "whole_training_client_upload_MiB": float(
            df["client_upload_bytes_total"].sum() / (1024.0 * 1024.0)
        ),
        "whole_training_model_downlink_MiB": float(
            df["model_downlink_bytes_total"].sum() / (1024.0 * 1024.0)
        ),
        "whole_training_aggregate_to_key_owner_MiB": float(
            df["aggregate_to_key_owner_bytes_total"].sum() / (1024.0 * 1024.0)
        ),
        "whole_training_handshake_MiB": float(
            df["setup_handshake_bytes_charged"].sum() / (1024.0 * 1024.0)
        ),
        "whole_training_ckks_context_distribution_MiB": float(
            df["setup_ckks_context_bytes_charged"].sum() / (1024.0 * 1024.0)
        ),
        "mean_upload_ratio": float(df["mean_upload_ratio"].mean()),
        "mean_ckks_err": float(df["mean_ckks_err"].mean()),
        "mean_ckks_encrypt_ms": float(df["mean_ckks_encrypt_ms"].mean()),
        "mean_kem_encaps_ms": float(df["mean_kem_encaps_ms"].mean()),
        "mean_aead_encrypt_ms": float(df["mean_aead_encrypt_ms"].mean()),
        "mean_kem_decaps_ms": float(df["kem_decaps_ms"].mean()),
        "mean_aead_decrypt_ms": float(df["aead_decrypt_ms"].mean()),
        "secure_protocol": checkpoint_identity["secure_protocol"],
        "pqc_identity_setup_ms": pqc_identity_setup_ms,
        "pqc_handshake_wire_bytes_total": pqc_handshake_wire_bytes_total,
        "pqc_mean_handshake_wire_bytes": pqc_mean_handshake_wire_bytes,
        "pqc_mean_handshake_time_ms": pqc_mean_handshake_time_ms,
        "mean_ckks_aggregate_ms": float(df["ckks_aggregate_ms"].mean()),
        "mean_ckks_decrypt_ms": float(df["ckks_decrypt_ms"].mean()),
        "mean_local_train_ms": float(df["mean_local_train_ms"].mean()),
        "mean_sparsify_ms": float(df["mean_sparsify_ms"].mean()),
        "mean_round_total_ms": float(df["round_total_ms"].mean()),
        "mean_adaptive_gamma_last5": float(df["mean_adaptive_gamma"].tail(5).mean()),
        "mean_global_stability_last5": float(df["global_stability"].tail(5).mean()),
    }
    temporary_summary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with open(temporary_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    os.replace(temporary_summary, summary_path)
    return df
