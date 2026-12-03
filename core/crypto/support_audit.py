"""Audit public sparse support metadata. These counts are NOT a privacy proof."""
from collections import Counter
from numbers import Integral


def audit_pack_support(selected_indices, vector_length: int, pack_size: int):
    if vector_length <= 0 or pack_size <= 0:
        raise ValueError("vector_length and pack_size must be positive")
    total = (vector_length + pack_size - 1) // pack_size
    counts = [0] * total
    for selected in selected_indices:
        if any(not isinstance(p, Integral) for p in selected):
            raise ValueError("pack indices must be integers")
        if len(set(selected)) != len(selected):
            raise ValueError("duplicate pack index within a client")
        for p in selected:
            if p < 0 or p >= total:
                raise ValueError("pack index out of range")
            counts[p] += 1
    active = [p for p, count in enumerate(counts) if count]
    singletons = [p for p, count in enumerate(counts) if count == 1]
    exposed_coordinates = sum(min(pack_size, vector_length - p * pack_size) for p in singletons)
    return {
        "support_active_packs": len(active),
        "support_singleton_packs": len(singletons),
        "support_singleton_fraction_active": len(singletons) / len(active) if active else 0.0,
        "support_singleton_coordinate_fraction": exposed_coordinates / vector_length,
        "support_min_contributors_active": min((counts[p] for p in active), default=0),
        "support_active_contributor_histogram": dict(
            sorted(Counter(counts[p] for p in active).items())
        ),
        # Retained for compatibility; this legacy histogram also has a zero
        # bucket for packs outside the round support union.
        "support_contributor_histogram": dict(sorted(Counter(counts).items())),
    }
