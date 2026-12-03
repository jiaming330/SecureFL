"""Side-effect-free validation for locally produced SecureFL checkpoints.

Validation is deliberately separated from loading.  In particular, RNG state is
tested on temporary generator instances so a rejected checkpoint cannot change
the process-wide training state.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import math
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch


FORMAL_CHECKPOINT_VERSION = 1
FORMAL_REQUIRED_FIELDS = {
    "version", "identity", "completed_round", "global_state", "error_feedback",
    "previous_global_update", "previous_previous_global_update",
    "client_rng_state", "python_random_state", "numpy_random_state",
    "torch_rng_state", "cuda_rng_state_all",
}

RESEARCH_CHECKPOINT_VERSION = 1
RESEARCH_REQUIRED_FIELDS = {
    "version", "identity", "completed_round", "global_state", "error_feedback",
    "previous_global_update", "previous_previous_global_update",
    "client_rng_state", "logs", "python_rng", "numpy_rng", "torch_rng",
    "cuda_rng", "resume_count", "ckks_keys_saved",
}


def validate_data_indices_file(
    path,
    *,
    expected_sha256: str | None = None,
    expected_arrays: Mapping[str, np.ndarray] | None = None,
) -> str:
    """Validate an external frozen ``data_indices.npz`` by identity and content."""
    from pathlib import Path

    source = Path(path)
    if not source.is_file():
        raise ValueError("Frozen data-index artifact is missing")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        raise ValueError("Frozen data-index artifact SHA-256 does not match")
    try:
        with np.load(source, allow_pickle=False) as archive:
            names = set(archive.files)
            if expected_arrays is not None and names != set(expected_arrays):
                raise ValueError("Frozen data-index array names do not match")
            for name in names:
                value = np.asarray(archive[name])
                if value.ndim != 1 or not np.issubdtype(value.dtype, np.integer):
                    raise ValueError(f"Frozen data-index array {name} must be one-dimensional integers")
                if value.size and (value < 0).any():
                    raise ValueError(f"Frozen data-index array {name} contains negative indices")
                if expected_arrays is not None:
                    wanted = np.asarray(expected_arrays[name])
                    if value.dtype != wanted.dtype or not np.array_equal(value, wanted):
                        raise ValueError(f"Frozen data-index array {name} content does not match")
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("Frozen"):
            raise
        raise ValueError("Frozen data-index artifact is unreadable") from exc
    return digest


def _plain_int(value: object, *, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum} (bool is not accepted)")
    return value


def _finite_tensor(
    value: object,
    *,
    field: str,
    length: int | None = None,
    expected_dtype: torch.dtype | None = None,
    expected_device: str | None = None,
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{field} must be a tensor")
    if value.layout != torch.strided or value.ndim != 1:
        raise ValueError(f"{field} must be a dense one-dimensional tensor")
    if length is not None and value.numel() != length:
        raise ValueError(f"{field} has length {value.numel()}, expected {length}")
    if not (value.is_floating_point() or value.is_complex()):
        raise TypeError(f"{field} must have a floating or complex dtype")
    if expected_dtype is not None and value.dtype != expected_dtype:
        raise ValueError(f"{field} must have dtype {expected_dtype}")
    if expected_device is not None and value.device.type != expected_device:
        raise ValueError(f"{field} must be on {expected_device}")
    if not torch.isfinite(value.detach().cpu()).all().item():
        raise ValueError(f"{field} contains non-finite values")
    return value


def _validate_model_state(
    value: object,
    *,
    field: str,
    expected: Mapping[str, torch.Tensor] | None,
) -> tuple[Mapping[str, torch.Tensor], int]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{field} must be a non-empty mapping")
    if not all(isinstance(key, str) and isinstance(tensor, torch.Tensor) for key, tensor in value.items()):
        raise TypeError(f"{field} must map string parameter names to tensors")
    if expected is not None:
        if list(value) != list(expected):
            raise ValueError(f"{field} model key order does not match the independently expected model")
        for key, tensor in value.items():
            wanted = expected[key]
            if tuple(tensor.shape) != tuple(wanted.shape) or tensor.dtype != wanted.dtype:
                raise ValueError(f"{field}.{key} shape/dtype does not match the expected model")
    total = 0
    for key, tensor in value.items():
        if tensor.layout != torch.strided:
            raise ValueError(f"{field}.{key} must be a dense tensor")
        if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor.detach().cpu()).all().item():
            raise ValueError(f"{field}.{key} contains non-finite values")
        total += tensor.numel()
    return value, total


def _client_id(value: object, *, field: str) -> int:
    return _plain_int(value, field=field, minimum=0)


def _validate_error_feedback(
    value: object,
    *,
    vector_length: int,
    allowed_client_ids: set[int] | None,
    required_client_ids: set[int] | None = None,
    strict_float32: bool = False,
) -> None:
    if not isinstance(value, Mapping):
        raise TypeError("error_feedback must be a mapping")
    if "buffers" not in value or "last_stats" not in value:
        raise ValueError("error_feedback must contain buffers and last_stats")
    buffers, stats = value["buffers"], value["last_stats"]
    if not isinstance(buffers, Mapping) or not isinstance(stats, Mapping):
        raise TypeError("error_feedback buffers and last_stats must be mappings")
    buffer_ids: set[int] = set()
    for raw_id, tensor in buffers.items():
        cid = _client_id(raw_id, field="error_feedback.buffers client id")
        if cid in buffer_ids:
            raise ValueError("error_feedback contains duplicate normalized client ids")
        buffer_ids.add(cid)
        _finite_tensor(
            tensor, field=f"error_feedback.buffers[{cid}]", length=vector_length,
            expected_dtype=torch.float32 if strict_float32 else None,
            expected_device="cpu" if strict_float32 else None,
        )
    if allowed_client_ids is not None and not buffer_ids.issubset(allowed_client_ids):
        raise ValueError("error_feedback contains a client outside the frozen client calendar")
    stats_ids: set[int] = set()
    for raw_id, row in stats.items():
        cid = _client_id(raw_id, field="error_feedback.last_stats client id")
        if cid in stats_ids:
            raise ValueError("error_feedback.last_stats contains duplicate normalized client ids")
        stats_ids.add(cid)
        if cid not in buffer_ids:
            raise ValueError("error_feedback.last_stats contains a client without a residual buffer")
        if not isinstance(row, Mapping):
            raise TypeError(f"error_feedback.last_stats[{cid}] must be a mapping")
        for name, metric in row.items():
            if not isinstance(name, str) or isinstance(metric, bool) or not isinstance(metric, (int, float, np.number)):
                raise TypeError(f"error_feedback.last_stats[{cid}] has a non-numeric metric")
            if not math.isfinite(float(metric)):
                raise ValueError(f"error_feedback.last_stats[{cid}] contains a non-finite metric")
    if required_client_ids is not None:
        required = set(required_client_ids)
        if buffer_ids != required or stats_ids != required:
            raise ValueError(
                "error_feedback buffers/stats must exactly match all required participating clients"
            )
        if strict_float32 and any(not stats[cid] for cid in required):
            raise ValueError("error_feedback statistics cannot be empty for a participating client")


def _validate_python_rng(value: object, *, field: str) -> None:
    try:
        probe = random.Random()
        probe.setstate(deepcopy(value))
        probe.random()
    except Exception as exc:
        raise ValueError(f"{field} is not restorable") from exc


def _validate_numpy_rng(value: object, *, field: str) -> None:
    try:
        probe = np.random.RandomState()
        probe.set_state(deepcopy(value))
        probe.random_sample()
    except Exception as exc:
        raise ValueError(f"{field} is not restorable") from exc


def _validate_client_rng(value: object, *, field: str) -> None:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{field} must be a non-empty NumPy bit-generator state")
    name = value.get("bit_generator")
    cls = getattr(np.random, str(name), None)
    if cls is None:
        raise ValueError(f"{field} names an unsupported bit generator")
    try:
        bitgen = cls()
        bitgen.state = deepcopy(dict(value))
        np.random.Generator(bitgen).random()
    except Exception as exc:
        raise ValueError(f"{field} is not restorable") from exc


def _validate_client_rng_target(value: object, target: object, *, field: str) -> None:
    """Prove state compatibility with the generator that production will mutate."""
    try:
        if isinstance(target, np.random.Generator):
            probe = deepcopy(target)
        elif isinstance(target, str):
            cls = getattr(np.random, target, None)
            if cls is None:
                raise ValueError("unknown target bit generator")
            probe = np.random.Generator(cls())
        else:
            raise TypeError("target must be a NumPy Generator or bit-generator name")
        probe.bit_generator.state = deepcopy(value)
        probe.random()
    except Exception as exc:
        raise ValueError(f"{field} does not match the actual target generator") from exc


def _parse_client_calendar(logs: Sequence, *, label: str) -> list[list[int]]:
    cohorts: list[list[int]] = []
    for index, row in enumerate(logs):
        selected = row.get("selected_clients") if isinstance(row, Mapping) else None
        if not isinstance(selected, str) or not selected:
            raise ValueError(f"{label}.logs[{index}].selected_clients is missing")
        tokens = selected.split(",")
        try:
            ids = [int(token) for token in tokens]
        except ValueError as exc:
            raise ValueError(f"{label}.logs[{index}].selected_clients must contain integer IDs") from exc
        if ids != sorted(set(ids)) or any(str(cid) != token or cid < 0 for cid, token in zip(ids, tokens)):
            raise ValueError(f"{label}.logs[{index}].selected_clients is not canonical")
        cohorts.append(ids)
    return cohorts


def _identity_uses_error_feedback(identity: Mapping[str, Any]) -> bool:
    method = identity.get("method")
    return isinstance(method, str) and method.startswith("balanced_ef")


def _validate_torch_rng(value: object, *, field: str, device: str = "cpu") -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1 or value.numel() == 0:
        raise ValueError(f"{field} must be a non-empty one-dimensional uint8 tensor")
    try:
        generator = torch.Generator(device=device)
        generator.set_state(value.detach().cpu().clone())
        torch.rand(1, generator=generator, device=device)
    except Exception as exc:
        raise ValueError(f"{field} is not restorable") from exc


def _validate_cuda_rng(value: object, *, field: str, expected_count: int | None) -> None:
    if value is None:
        if expected_count not in (None, 0):
            raise ValueError(f"{field} is missing for the expected CUDA devices")
        return
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field} must be a list/tuple or None")
    if expected_count is not None and len(value) != expected_count:
        raise ValueError(f"{field} has the wrong number of device states")
    for index, state in enumerate(value):
        if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.ndim != 1 or state.numel() == 0:
            raise ValueError(f"{field}[{index}] is malformed")
        if torch.cuda.is_available() and index < torch.cuda.device_count():
            _validate_torch_rng(state, field=f"{field}[{index}]", device=f"cuda:{index}")


def _validate_identity(actual: object, expected: Mapping[str, Any] | None, *, field: str) -> None:
    if not isinstance(actual, Mapping) or not actual:
        raise ValueError(f"{field} must be a non-empty mapping")
    if expected is not None and dict(actual) != dict(expected):
        raise ValueError(
            f"{field} identity/configuration does not match the independently frozen expectation"
        )


def _validate_common(
    checkpoint: object,
    *,
    label: str,
    required: set[str],
    expected_identity: Mapping[str, Any] | None,
    expected_model_state: Mapping[str, torch.Tensor] | None,
    allowed_client_ids: set[int] | None,
    python_field: str,
    numpy_field: str,
    torch_field: str,
    cuda_field: str,
    expected_cuda_device_count: int | None,
) -> tuple[dict, int]:
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{label} checkpoint is not a mapping")
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"{label} checkpoint is missing required fields: {sorted(missing)}")
    version = checkpoint["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError(f"{label} checkpoint has unsupported schema version")
    completed = _plain_int(checkpoint["completed_round"], field=f"{label}.completed_round", minimum=1)
    _validate_identity(checkpoint["identity"], expected_identity, field=f"{label}.identity")
    _, vector_length = _validate_model_state(
        checkpoint["global_state"], field=f"{label}.global_state", expected=expected_model_state,
    )
    _validate_error_feedback(
        checkpoint["error_feedback"], vector_length=vector_length,
        allowed_client_ids=allowed_client_ids,
    )
    _finite_tensor(checkpoint["previous_global_update"], field=f"{label}.previous_global_update", length=vector_length)
    previous_previous = checkpoint["previous_previous_global_update"]
    if completed >= 2:
        _finite_tensor(previous_previous, field=f"{label}.previous_previous_global_update", length=vector_length)
    elif previous_previous is not None:
        _finite_tensor(previous_previous, field=f"{label}.previous_previous_global_update", length=vector_length)
    _validate_client_rng(checkpoint["client_rng_state"], field=f"{label}.client_rng_state")
    _validate_python_rng(checkpoint[python_field], field=f"{label}.{python_field}")
    _validate_numpy_rng(checkpoint[numpy_field], field=f"{label}.{numpy_field}")
    _validate_torch_rng(checkpoint[torch_field], field=f"{label}.{torch_field}")
    _validate_cuda_rng(
        checkpoint[cuda_field], field=f"{label}.{cuda_field}",
        expected_count=expected_cuda_device_count,
    )
    return checkpoint, completed


def validate_formal_checkpoint(
    checkpoint: object,
    *,
    label: str,
    expected_identity: Mapping[str, Any] | None = None,
    expected_model_state: Mapping[str, torch.Tensor] | None = None,
    allowed_client_ids: set[int] | None = None,
    expected_cuda_device_count: int | None = None,
    expected_client_rng: object | None = None,
    required_client_ids: set[int] | None = None,
    require_ef_state: bool | None = None,
    expected_completed_round: int | None = None,
) -> dict:
    checked, completed = _validate_common(
        checkpoint, label=label, required=FORMAL_REQUIRED_FIELDS,
        expected_identity=expected_identity, expected_model_state=expected_model_state,
        allowed_client_ids=allowed_client_ids,
        python_field="python_random_state", numpy_field="numpy_random_state",
        torch_field="torch_rng_state", cuda_field="cuda_rng_state_all",
        expected_cuda_device_count=expected_cuda_device_count,
    )
    if expected_completed_round is not None and completed != expected_completed_round:
        raise ValueError(f"{label}.completed_round does not match the independent round log")
    if expected_client_rng is not None:
        _validate_client_rng_target(
            checked["client_rng_state"], expected_client_rng,
            field=f"{label}.client_rng_state",
        )
    uses_ef = _identity_uses_error_feedback(checked["identity"]) if require_ef_state is None else require_ef_state
    required = set(required_client_ids or ()) if uses_ef else set()
    if required_client_ids is not None or require_ef_state is not None:
        _, vector_length = _validate_model_state(
            checked["global_state"], field=f"{label}.global_state", expected=expected_model_state,
        )
        _validate_error_feedback(
            checked["error_feedback"], vector_length=vector_length,
            allowed_client_ids=allowed_client_ids, required_client_ids=required,
            strict_float32=True,
        )
        _finite_tensor(
            checked["previous_global_update"], field=f"{label}.previous_global_update",
            length=vector_length, expected_dtype=torch.float32, expected_device="cpu",
        )
        previous_previous = checked["previous_previous_global_update"]
        if previous_previous is not None:
            _finite_tensor(
                previous_previous, field=f"{label}.previous_previous_global_update",
                length=vector_length, expected_dtype=torch.float32, expected_device="cpu",
            )
    return checked


def validate_research_checkpoint(
    checkpoint: object,
    *,
    label: str,
    expected_identity: Mapping[str, Any],
    expected_model_state: Mapping[str, torch.Tensor] | None = None,
    allowed_client_ids: set[int] | None = None,
    expected_cuda_device_count: int | None = None,
    expected_client_rng: object | None = None,
    required_client_ids: set[int] | None = None,
    require_ef_state: bool | None = None,
    expected_max_round: int | None = None,
    expected_cohorts: Sequence[Sequence[int]] | None = None,
) -> dict:
    checked, completed = _validate_common(
        checkpoint, label=label, required=RESEARCH_REQUIRED_FIELDS,
        expected_identity=expected_identity, expected_model_state=expected_model_state,
        allowed_client_ids=allowed_client_ids,
        python_field="python_rng", numpy_field="numpy_rng", torch_field="torch_rng",
        cuda_field="cuda_rng", expected_cuda_device_count=expected_cuda_device_count,
    )
    logs = checked["logs"]
    if not isinstance(logs, Sequence) or isinstance(logs, (str, bytes)) or len(logs) != completed:
        raise ValueError(f"{label}.logs must contain exactly one record per completed round")
    rounds = []
    for index, row in enumerate(logs, 1):
        if not isinstance(row, Mapping):
            raise TypeError(f"{label}.logs[{index - 1}] must be a mapping")
        rounds.append(_plain_int(row.get("round"), field=f"{label}.logs[{index - 1}].round", minimum=1))
        selected = row.get("selected_clients")
        if not isinstance(selected, str) or not selected.strip():
            raise ValueError(f"{label}.logs[{index - 1}].selected_clients is missing")
    if rounds != list(range(1, completed + 1)):
        raise ValueError(f"{label}.logs round calendar is not contiguous")
    cohorts = _parse_client_calendar(logs, label=label)
    observed = {cid for cohort in cohorts for cid in cohort}
    if allowed_client_ids is not None and not observed.issubset(allowed_client_ids):
        raise ValueError(f"{label}.logs contains a client outside the frozen client calendar")
    if expected_cohorts is not None and cohorts != [list(row) for row in expected_cohorts[:completed]]:
        raise ValueError(f"{label}.logs differs from the independently expected calendar")
    if expected_max_round is not None and completed > expected_max_round:
        raise ValueError(f"{label}.completed_round is beyond the target round count")
    if expected_client_rng is not None:
        _validate_client_rng_target(
            checked["client_rng_state"], expected_client_rng,
            field=f"{label}.client_rng_state",
        )
    method = checked["identity"].get("method")
    uses_ef = _identity_uses_error_feedback(checked["identity"]) if require_ef_state is None else require_ef_state
    if require_ef_state is None and method is None:
        required = None  # Legacy generic fixtures did not declare method semantics.
    else:
        required = set(required_client_ids) if required_client_ids is not None else observed
        required = required if uses_ef else set()
    _, vector_length = _validate_model_state(
        checked["global_state"], field=f"{label}.global_state", expected=expected_model_state,
    )
    _validate_error_feedback(
        checked["error_feedback"], vector_length=vector_length,
        allowed_client_ids=allowed_client_ids, required_client_ids=required,
        strict_float32=True,
    )
    _finite_tensor(
        checked["previous_global_update"], field=f"{label}.previous_global_update",
        length=vector_length, expected_dtype=torch.float32, expected_device="cpu",
    )
    previous_previous = checked["previous_previous_global_update"]
    if previous_previous is not None:
        _finite_tensor(
            previous_previous, field=f"{label}.previous_previous_global_update",
            length=vector_length, expected_dtype=torch.float32, expected_device="cpu",
        )
    _plain_int(checked["resume_count"], field=f"{label}.resume_count", minimum=0)
    if checked["ckks_keys_saved"] is not False:
        raise ValueError(f"{label}.ckks_keys_saved must be exactly false")
    return checked
