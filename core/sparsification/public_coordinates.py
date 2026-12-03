"""Established public gather/scatter controls, not a new compression algorithm."""
import hashlib
import json
import numpy as np
import torch
from .support_policy import parameter_packs
from .layer_quota import layer_body_quotas, sample_layer_body
from .filter_control import sample_filter_body, integer


class PublicCoordinateCodec:
    def __init__(self, length, layer_ranges, pack_size, budget, policy, round_index, model_shapes=None):
        if policy.get("kind") not in {"block", "strided", "coordinate", "layer_uniform", "layer_window", "layer_permuted_window", "filter_uniform", "filter_window", "filter_permuted_window"}:
            raise ValueError("Unknown public coordinate codec kind")
        if not isinstance(round_index, int) or round_index < 1 or pack_size < 1:
            raise ValueError("Positive round and pack size required")
        protected = parameter_packs(layer_ranges, pack_size, policy.get("protected_parameters", []))
        total = (length + pack_size - 1) // pack_size
        if not protected or protected != list(range(min(protected), total)):
            raise ValueError("Public coordinate controls require contiguous protected tail packs")
        if not isinstance(budget, int) or not len(protected) < budget <= total:
            raise ValueError("Budget must cover protected tail and at least one body pack")
        start = min(protected) * pack_size
        free = budget - len(protected)
        rng = np.random.default_rng(np.random.SeedSequence([int(policy.get("schedule_seed", 1601)), round_index]))
        self.group_ids = None
        self.layer_quotas = None
        self.filter_quotas = None
        self.permutation_sha256 = None
        if policy["kind"] in {"block", "strided"}:
            packs = sorted(rng.choice(min(protected), free, replace=False).tolist())
            self.group_ids = packs
            if policy["kind"] == "block":
                body = np.concatenate([np.arange(p * pack_size, (p + 1) * pack_size) for p in packs])
            else:
                # Same abstract groups and time schedule, different fixed mapping.
                # Canonical coordinate order keeps all clients' encoded slots aligned.
                body = np.sort(np.concatenate([np.arange(p, start, min(protected)) for p in packs]))
        elif policy["kind"] == "coordinate":
            body = np.sort(rng.choice(start, free * pack_size, replace=False))
        else:
            self.layer_quotas = layer_body_quotas(layer_ranges, start, free * pack_size)
            kind = policy['kind']
            if kind.startswith('filter_'):
                if model_shapes is None:
                    raise ValueError('Filter controls require original model tensor shapes')
                for name,a,b in layer_ranges:
                    if name not in model_shapes or int(np.prod(model_shapes[name])) != b-a:
                        raise ValueError('Model shape does not match original tensor range')
                body,self.filter_quotas = sample_filter_body(self.layer_quotas,model_shapes,kind,
                    policy.get('schedule_seed',1601),round_index,policy.get('permutation_seed'))
            else:
                body = sample_layer_body(self.layer_quotas, 'layer_window' if kind=='layer_permuted_window' else kind,
                                         policy.get("schedule_seed", 1601), round_index)
            if kind=='layer_permuted_window':
                seed=integer(policy.get('permutation_seed'),'permutation_seed')
                permutation=np.arange(length,dtype=np.int64)
                for layer,(_,a,b,_) in enumerate(self.layer_quotas):
                    generator=np.random.default_rng(np.random.SeedSequence([seed,28,layer]))
                    permutation[a:b]=a+generator.permutation(b-a)
                body=np.sort(permutation[body])
                self.permutation_sha256=hashlib.sha256(permutation.astype('<i8').tobytes()).hexdigest()
        indices = np.concatenate([body, np.arange(start, length)]).astype(np.int64)
        self.indices = torch.from_numpy(indices)
        self.length, self.output_length, self.pack_size = length, len(indices), pack_size
        self.budget, self.protected_start = budget, start
        self.kind, self.round_index = policy["kind"], round_index
        self.support_sha256 = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
        assert (self.output_length + pack_size - 1) // pack_size == budget

    def encode(self, values):
        if values.shape[-1] != self.length:
            raise ValueError("Original vector length mismatch")
        return values.index_select(-1, self.indices.to(values.device))

    def decode(self, values):
        if values.shape[-1] != self.output_length:
            raise ValueError("Encoded vector length mismatch")
        decoded = values.new_zeros((*values.shape[:-1], self.length))
        decoded.index_copy_(-1, self.indices.to(values.device), values)
        return decoded

    def project(self, values):
        return self.decode(self.encode(values))

    def diagnostics(self, layer_ranges, buffers, clients, protected_names):
        coverage = {name: float(((self.indices >= start) & (self.indices < end)).sum()) / (end - start)
                    for name, start, end in layer_ranges}
        residuals = {name: float(np.mean([float(torch.linalg.vector_norm(buffers[c][start:end].double()))
                                          if c in buffers else 0. for c in clients]))
                     for name, start, end in layer_ranges}
        dump = lambda x: json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)
        result = {"support_strategy": "public_" + self.kind, "support_index_space": "encoded_vector",
                "public_support_sha256": self.support_sha256,
                "public_group_ids_json": dump(self.group_ids),
                "encoded_scalar_count": self.output_length,
                "coordinate_keep_ratio": self.output_length / self.length,
                "mean_parameter_coverage_json": dump(coverage),
                "zero_coverage_client_fraction_json": dump({k: float(v == 0.) for k, v in coverage.items()}),
                "mean_parameter_residual_l2_json": dump(residuals),
                "head_complete_client_fraction": float(all(coverage[k] == 1. for k in protected_names))}
        if self.layer_quotas is not None:
            result.update(public_layer_body_quota_json=dump({name: q for name, _, _, q in self.layer_quotas}),
                          public_layer_body_size_json=dump({name: end-start for name, start, end, _ in self.layer_quotas}),
                          public_quota_rule="largest_remainder_integer_flatten_tie",
                          public_sampling_law="uniform_without_replacement" if self.kind == "layer_uniform" else "uniform_cyclic_window")
        if self.kind=='layer_permuted_window':
            result.update(public_sampling_law='fixed_tensor_permutation_of_cyclic_window',
                          public_permutation_sha256=self.permutation_sha256)
        if self.filter_quotas is not None:
            result.update(public_sampling_law=self.kind,
                          public_filter_quota_rule='systematic_integer_offset_unbiased_v1',
                          public_filter_quotas_json=dump(self.filter_quotas))
        return result
