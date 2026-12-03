"""Trusted local round-boundary checkpoints for the fixed V14 baselines.

CKKS key material is deliberately excluded. A resumed encrypted run starts a
fresh CKKS context and encryption randomness; this is logged, not bitwise replay.
"""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch

from .research_resume_contract import validate_research_resume_payload


def atomic_csv(rows, path):
    path = Path(path)
    temporary = path.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def save_round(path, identity, completed_round, global_state, ef,
               previous_update, previous_previous_update, rng, logs, resume_count):
    payload = {
        "version": 1, "identity": identity, "completed_round": completed_round,
        "global_state": global_state, "error_feedback": ef.state_dict(),
        "previous_global_update": previous_update,
        "previous_previous_global_update": previous_previous_update,
        "client_rng_state": rng.bit_generator.state, "logs": logs,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "resume_count": resume_count,
        "ckks_keys_saved": False,
    }
    path = Path(path)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    atomic_csv(logs, path.parent / "progress.csv")


def load_round(path, identity, ef, rng, *, expected_model_state=None,
               allowed_client_ids=None, expected_max_round=None,
               expected_cohorts=None, require_ef_state=True):
    # Only used for checkpoints created locally by this runner. Never load an
    # untrusted downloaded checkpoint with weights_only=False.
    if expected_model_state is None:
        raise ValueError("Research restore requires an independently expected model schema")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    validate_research_resume_payload(
        payload, identity, ef, rng, expected_model_state=expected_model_state,
        allowed_client_ids=allowed_client_ids, expected_max_round=expected_max_round,
        expected_cohorts=expected_cohorts, require_ef_state=require_ef_state,
    )
    logs = payload["logs"]
    if [int(row["round"]) for row in logs] != list(range(1, payload["completed_round"] + 1)):
        raise ValueError("Checkpoint round history is not contiguous")
    ef.load_state_dict(payload["error_feedback"])
    rng.bit_generator.state = payload["client_rng_state"]
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if torch.cuda.is_available() and payload["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return payload
