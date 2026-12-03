"""Read-only same-input CKKS diagnostics for the in-process research harness.

These aggregate error summaries are local diagnostic information, not a claim
that a distributed coordinator may access plaintext updates. No keys or vectors
are added to logs; deployment and access controls require a separate contract.
"""
import torch


def observe_aggregate(raw, consumed, reference, codec):
    if raw.dtype != torch.float64 or reference.dtype != torch.float64:
        raise ValueError('Raw CKKS output and same-input reference must remain float64')
    for value in (raw, consumed, reference):
        if value.ndim != 1 or value.numel() != codec.output_length or not torch.isfinite(value).all():
            raise ValueError('Invalid numerical observation input')
    raw = raw.detach().cpu()
    used = consumed.detach().cpu().double()
    reference = reference.detach().cpu()
    # Transport-only callers may provide mapping metadata without a decoder.
    # Record N/A in that case; never turn unavailable validation into success.
    mapping_observed = callable(getattr(codec, 'decode', None))
    full = codec.decode(consumed.detach().cpu()) if mapping_observed else None
    if mapping_observed:
        mask = torch.ones(codec.length, dtype=torch.bool)
        mask[codec.indices.cpu()] = False
        outside = full[mask]
    def max_abs(value):
        return float(value.abs().max()) if value.numel() else 0.0
    return {
        'schema_version': 1,
        'scope': 'local_in_process_same_input_diagnostic_no_distributed_plaintext_access_claim',
        'raw_dtype': str(raw.dtype), 'consumed_dtype': str(consumed.dtype),
        'reference_dtype': str(reference.dtype),
        'encoded_length': codec.output_length, 'model_length': codec.length,
        'raw_max_abs_error': max_abs(raw-reference),
        'raw_l2_error': float(torch.linalg.vector_norm(raw-reference)),
        'consumed_max_abs_error': max_abs(used-reference),
        'consumed_l2_error': float(torch.linalg.vector_norm(used-reference)),
        'cast_max_abs_change': max_abs(used-raw),
        'reference_l2': float(torch.linalg.vector_norm(reference)),
        'inverse_mapping_observed': mapping_observed,
        'inverse_mapping_selected_exact': torch.equal(full.index_select(0,codec.indices.cpu()),consumed.detach().cpu()) if mapping_observed else None,
        'inverse_mapping_off_support_max_abs': max_abs(outside) if mapping_observed else None,
        'reference_used_for_model_update': False,
    }
