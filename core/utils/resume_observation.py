"""Research-only observation after restore, before next-round selection/SGD.

This records local training state. It is not evidence that a process was killed,
that a session was rebuilt, or that subsequent encrypted trajectories coincide.
Only trusted, locally generated checkpoints may be loaded by the offline audit.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import struct

import numpy as np
import torch


FIELDS = (
    "version", "identity", "completed_round", "global_state", "error_feedback",
    "previous_global_update", "previous_previous_global_update", "client_rng_state",
    "logs", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "resume_count", "ckks_keys_saved",
)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def typed(value):
    """Typed exact-value representation; preserve float bits and tensor schema.

    Explicit NaN diagnostic placeholders retain their bits, not Python NaN ==
    NaN semantics. Finite learning tensors are checked separately by validators.
    """
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise ValueError("Observation requires dense tensors")
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return ["tensor", str(value.dtype), list(value.shape), str(value.device), hashlib.sha256(raw).hexdigest()]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("Object arrays are not observation state")
        return ["ndarray", value.dtype.str, list(value.shape), hashlib.sha256(value.tobytes(order="C")).hexdigest()]
    if isinstance(value, np.generic):
        return ["numpy_scalar", value.dtype.str, value.tobytes().hex()]
    if value is None: return ["none"]
    if type(value) is bool: return ["bool", value]
    if type(value) is int: return ["int", str(value)]
    if type(value) is float: return ["float64", struct.pack(">d", value).hex()]
    if type(value) is str: return ["str", value]
    if isinstance(value, (tuple, list)):
        return ["tuple" if isinstance(value, tuple) else "list", [typed(item) for item in value]]
    if isinstance(value, dict):
        if any(type(k) not in (str, int) for k in value):
            raise ValueError("Observation dictionary keys must be str or int")
        # All dictionary insertion orders are retained, including model layout.
        return ["mapping", [[typed(key), typed(item)] for key, item in value.items()]]
    raise TypeError(f"Unsupported observation type: {type(value).__name__}")


def signature(value):
    return hashlib.sha256(json.dumps(typed(value), separators=(",", ":"), ensure_ascii=True,
                                     allow_nan=False).encode()).hexdigest()


def live_rng(rng):
    return {"client_rng_state": deepcopy(rng.bit_generator.state),
            "python_rng": random.getstate(), "numpy_rng": deepcopy(np.random.get_state()),
            "torch_rng": torch.get_rng_state().clone(),
            "cuda_rng": [v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None}


def capture_live_state(*, identity, completed_round, global_state, ef,
                       previous_global_update, previous_previous_global_update,
                       rng, logs, resume_count):
    # Every value comes from live trainer state after assignment, not from the
    # returned checkpoint dictionary. Clones avoid aliasing subsequent updates.
    result = {"version": 1, "identity": deepcopy(identity), "completed_round": completed_round,
              "global_state": deepcopy(global_state),
              # The normal export API casts buffers to CPU float32 and keys to
              # int. Observe the declared implementation's raw stores so such
              # normalization cannot conceal a wrong live dtype/device/key.
              "error_feedback": deepcopy({"buffers": ef._buffers, "last_stats": ef._last_stats}),
              "previous_global_update": deepcopy(previous_global_update),
              "previous_previous_global_update": deepcopy(previous_previous_global_update),
              "logs": deepcopy(logs), "resume_count": resume_count, "ckks_keys_saved": False}
    result.update(live_rng(rng))
    return {key: result[key] for key in FIELDS}


def write_live_observation(directory, *, checkpoint_path, data_indices_path,
                           next_round, **live):
    destination = Path(directory)
    # Never overwrite a previous observation, checkpoint, or result directory.
    destination.mkdir(parents=True, exist_ok=False)
    checkpoint_before = sha_file(checkpoint_path)
    data_before = sha_file(data_indices_path)
    rng_before = signature(live_rng(live["rng"]))
    snapshot = capture_live_state(**live)
    if type(next_round) is not int or next_round != snapshot["completed_round"] + 1:
        raise ValueError("Observation must precede the next round")
    path = destination / "runtime_state.pt"
    torch.save(snapshot, path)
    field_hashes = {key: signature(snapshot[key]) for key in FIELDS}
    rng_after = signature(live_rng(live["rng"]))
    if rng_before != rng_after:
        raise RuntimeError("Observation changed live RNG; continuation stopped")
    if checkpoint_before != sha_file(checkpoint_path) or data_before != sha_file(data_indices_path):
        raise RuntimeError("Checkpoint or data indices changed during observation")
    record = {"schema": "securefl_resume_observation_v1", "stage": "after_restore_before_next_round_selection",
              "pid": os.getpid(), "completed_round": snapshot["completed_round"], "next_round": next_round,
              "runtime_resume_count": snapshot["resume_count"], "checkpoint_sha256": checkpoint_before,
              "data_indices_sha256": data_before, "runtime_state_sha256": sha_file(path),
              "field_signatures": field_hashes, "rng_unchanged_by_observation": True,
              "process_interruption_proven": False, "c3_passed": None}
    (destination / "OBSERVATION.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def compare_states(saved, actual, *, expected_identity, expected_model_state,
                   expected_cohorts, allowed_client_ids, expected_completed_round,
                   expected_client_rng, expected_cuda_device_count):
    """Compare against independent identity/schema/calendar before equality.

    This narrow gate tests a restore boundary, not C3 as a whole. Caller must
    establish original file provenance and the capture location separately.
    """
    from utils.checkpoint_validation import validate_research_checkpoint
    if type(expected_completed_round) is not int or expected_completed_round < 1:
        raise ValueError("Expected interruption round must be an explicit integer")
    if expected_identity is None or expected_model_state is None or expected_cohorts is None:
        raise ValueError("Independent identity, model schema and calendar are required")
    for name, payload in (("checkpoint", saved), ("live_state", actual)):
        if not isinstance(payload, dict) or set(payload) != set(FIELDS):
            raise ValueError(f"{name}: missing or undeclared top-level fields")
        if set(payload["error_feedback"]) != {"buffers", "last_stats"}:
            raise ValueError(f"{name}: undeclared EF state fields")
        validate_research_checkpoint(payload, label=name, expected_identity=expected_identity,
            expected_model_state=expected_model_state, allowed_client_ids=allowed_client_ids,
            expected_cohorts=expected_cohorts, expected_max_round=expected_completed_round,
            expected_client_rng=expected_client_rng, expected_cuda_device_count=expected_cuda_device_count,
            require_ef_state=True)
        if payload["completed_round"] != expected_completed_round:
            raise ValueError(f"{name}: wrong interruption round")
    if actual["resume_count"] != saved["resume_count"] + 1:
        raise ValueError("Live resume_count must increment exactly once")
    mismatches = [key for key in FIELDS if key != "resume_count" and signature(saved[key]) != signature(actual[key])]
    if mismatches:
        raise ValueError("Restore boundary differs: " + ", ".join(mismatches))
    return {"restore_boundary_matches": True, "fields_equal": len(FIELDS)-1,
            "resume_count_increment": 1, "completed_round": expected_completed_round,
            "scope": "actual in-memory restore boundary only; not process interruption or C3 acceptance",
            "c3_passed": None}


def audit_files(checkpoint_path, observation_directory, *, expected_checkpoint_sha256,
                expected_data_sha256, **expected):
    """For trusted local .pt files only; does not accept network artifacts."""
    directory = Path(observation_directory)
    record = json.loads((directory / "OBSERVATION.json").read_text(encoding="utf-8"))
    if record.get("schema") != "securefl_resume_observation_v1" or record.get("stage") != "after_restore_before_next_round_selection":
        raise ValueError("Unknown observation stage/schema")
    if sha_file(checkpoint_path) != expected_checkpoint_sha256 or record["checkpoint_sha256"] != expected_checkpoint_sha256:
        raise ValueError("Original checkpoint identity differs")
    if record["data_indices_sha256"] != expected_data_sha256:
        raise ValueError("Data-index identity differs")
    path = directory / "runtime_state.pt"
    if sha_file(path) != record["runtime_state_sha256"]:
        raise ValueError("Observed snapshot file changed")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actual = torch.load(path, map_location="cpu", weights_only=False)
    if {key: signature(actual[key]) for key in FIELDS} != record["field_signatures"]:
        raise ValueError("Observed field hashes differ")
    if (record["completed_round"] != actual["completed_round"]
            or record["next_round"] != actual["completed_round"]+1
            or record["runtime_resume_count"] != actual["resume_count"]
            or record["rng_unchanged_by_observation"] is not True):
        raise ValueError("Observed metadata differs from snapshot")
    return compare_states(saved, actual, **expected)
