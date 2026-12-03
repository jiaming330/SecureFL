"""Read-only, experiment-side diagnostics; these are not server messages."""
import json
import math
import torch


def layer_update_diagnostics(layer_ranges, model_before, raw_updates, sent_updates, aggregate):
    """Unweighted mean client norms and aggregate energy by parameter tensor.

    Aggregate/model norms are measured before applying this round's update.
    Energy concentration describes tensor groups, not curvature or privacy.
    Double precision avoids squared float32 overflow in finite but large runs.
    """
    if not raw_updates or len(raw_updates) != len(sent_updates):
        raise ValueError("Matching nonempty raw/sent client vectors required")
    def norms(v):
        v = v.detach().cpu().double()
        return {name: float(torch.linalg.vector_norm(v[start:end])) for name, start, end in layer_ranges}
    model, agg = norms(model_before), norms(aggregate)
    raw, sent = [norms(v) for v in raw_updates], [norms(v) for v in sent_updates]
    mean = lambda items: {k: sum(item[k] for item in items) / len(items) for k in model}
    energy = {k: v * v for k, v in agg.items()}
    total = sum(energy.values())
    fractions = {k: v / total if total else 0. for k, v in energy.items()}
    dump = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "parameter_model_before_l2_json": dump(model),
        "mean_parameter_raw_update_l2_json": dump(mean(raw)),
        "mean_parameter_sent_update_l2_json": dump(mean(sent)),
        "parameter_aggregate_l2_json": dump(agg),
        "parameter_aggregate_energy_fraction_json": dump(fractions),
        "aggregate_max_parameter_energy_fraction": max(fractions.values(), default=0.),
        "aggregate_parameter_energy_entropy": -sum(p * math.log(p) for p in fractions.values() if p > 0),
    }
