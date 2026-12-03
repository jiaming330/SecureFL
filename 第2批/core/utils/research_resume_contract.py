"""Research loader checks against the actual target, before any restore mutation.

The shared R35 validator handles structural/restorability checks. These checks
add research-specific float32 EF, observed client history and target generator
contracts. They do not change training, selection or the EF recurrence.
"""
from copy import deepcopy
import numpy as np
import torch
from .checkpoint_validation import validate_research_checkpoint


def validate_research_resume_payload(payload, identity, ef, rng, *,
                                     expected_model_state=None, allowed_client_ids=None,
                                     expected_max_round=None, expected_cohorts=None,
                                     require_ef_state=True):
    validate_research_checkpoint(
        payload,label='research resume',expected_identity=identity,
        expected_model_state=expected_model_state,allowed_client_ids=allowed_client_ids,
        expected_cuda_device_count=(torch.cuda.device_count() if torch.cuda.is_available() else 0),
        expected_client_rng=rng, require_ef_state=require_ef_state,
        expected_max_round=expected_max_round, expected_cohorts=expected_cohorts,
    )
    n=payload['completed_round']
    if expected_max_round is not None and n>expected_max_round:
        raise ValueError('Checkpoint is beyond the target round count')
    # A state valid for MT19937 is not restorable into the actual PCG64 target.
    # Test the actual target class before modifying EF or process-wide RNG.
    target_rng=deepcopy(rng)
    try:
        target_rng.bit_generator.state=deepcopy(payload['client_rng_state'])
    except (ValueError,TypeError,KeyError) as exc:
        raise ValueError('Client RNG state does not match the actual target generator') from exc
    seen=set();cohorts=[]
    for row in payload['logs']:
        tokens=row['selected_clients'].split(',')
        try:ids=[int(token) for token in tokens]
        except (TypeError,ValueError) as exc:
            raise ValueError('Research checkpoint client calendar must contain integer IDs') from exc
        if ids!=sorted(set(ids)) or any(str(cid)!=token or cid<0 for cid,token in zip(ids,tokens)):
            raise ValueError('Research checkpoint client calendar is not canonical')
        if allowed_client_ids is not None and not set(ids)<=set(allowed_client_ids):
            raise ValueError('Research checkpoint calendar includes unknown clients')
        seen.update(ids);cohorts.append(ids)
    if expected_cohorts is not None:
        if len(expected_cohorts)<n or cohorts!=list(expected_cohorts[:n]):
            raise ValueError('Checkpoint calendar differs from independently expected cohorts')
    buffers=payload['error_feedback']['buffers'];stats=payload['error_feedback']['last_stats']
    expected_ids=seen if require_ef_state else set()
    if set(buffers)!=expected_ids or set(stats)!=expected_ids:
        raise ValueError('Research EF buffers/stats must match all previously participating clients')
    if require_ef_state and any(not stats[cid] for cid in expected_ids):
        raise ValueError('Research EF statistics cannot be empty for a participating client')
    for value in list(buffers.values())+[payload['previous_global_update'],payload['previous_previous_global_update']]:
        if value is not None and (value.dtype!=torch.float32 or value.device.type!='cpu'):
            raise ValueError('Research update and EF tensors must be CPU float32; no lossy conversion')
    # Exercise the exact EF implementation on an isolated target as well.
    probe_ef=deepcopy(ef);probe_ef.load_state_dict(payload['error_feedback'])
    return payload
