from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import torch

from sparsification.pack_topk import split_pack_ranges, num_packs


def estimate_ckks_comm_mb(
    vector_length: int,
    pack_size: int,
    uploaded_packs_per_client: int,
    measured_full_update_mb: float = 92.45,
) -> float:
    """Legacy communication estimator kept for comparison with old experiments.

    This is *not* used as the communication metric when real TenSEAL CKKS is
    enabled. In real mode, communication is measured from serialized ciphertext
    byte lengths.
    """
    full_packs = num_packs(vector_length, pack_size)
    if full_packs == 0:
        return 0.0
    return (
        float(measured_full_update_mb)
        * float(uploaded_packs_per_client)
        / float(full_packs)
    )


def _l2_error_measurements(reference: torch.Tensor, candidate: torch.Tensor, eps: float = 1e-12) -> Dict[str, float]:
    """Return raw signal/error norms as well as the relative CKKS error.

    The ratio ||reference-candidate||_2 / ||reference||_2 is the same quantity
    historically reported as ``ckks_relative_error``.  V6 additionally keeps
    the numerator and denominator so we can study whether CKKS approximation
    noise becomes large relative to the learning update signal over training.
    """
    reference = reference.detach().cpu().double().reshape(-1)
    candidate = candidate.detach().cpu().double().reshape(-1)
    signal_norm = float(torch.linalg.vector_norm(reference, ord=2).item())
    candidate_norm = float(torch.linalg.vector_norm(candidate, ord=2).item())
    error = candidate - reference
    error_norm = float(torch.linalg.vector_norm(error, ord=2).item())
    relative = error_norm if signal_norm <= eps else float(error_norm / (signal_norm + eps))

    dot_rc = float(torch.dot(reference, candidate).item())
    cosine = 1.0 if signal_norm <= eps and candidate_norm <= eps else float(
        dot_rc / (max(signal_norm * candidate_norm, eps))
    )
    cosine = max(-1.0, min(1.0, cosine))
    norm_ratio = float(candidate_norm / (signal_norm + eps)) if signal_norm > eps else 1.0

    if signal_norm > eps:
        ref_unit = reference / signal_norm
        parallel_signed = float(torch.dot(error, ref_unit).item())
        parallel_ratio = float(abs(parallel_signed) / (signal_norm + eps))
        orth = error - parallel_signed * ref_unit
        orth_ratio = float(torch.linalg.vector_norm(orth, ord=2).item() / (signal_norm + eps))
    else:
        parallel_ratio = 0.0
        orth_ratio = relative

    return {
        "ckks_relative_error": relative,
        "ckks_absolute_error_l2": error_norm,
        "plaintext_aggregate_l2": signal_norm,
        "decrypted_aggregate_l2": candidate_norm,
        "ckks_noise_to_update_ratio": relative,
        "ckks_update_cosine": cosine,
        "ckks_update_norm_ratio": norm_ratio,
        "ckks_signed_update_gain": float(dot_rc / (signal_norm ** 2)) if signal_norm > eps else float("nan"),
        "ckks_parallel_error_ratio": parallel_ratio,
        "ckks_orthogonal_error_ratio": orth_ratio,
    }


def _relative_l2_error(reference: torch.Tensor, candidate: torch.Tensor, eps: float = 1e-12) -> float:
    # Backward-compatible helper retained for old callers.
    return _l2_error_measurements(reference, candidate, eps=eps)["ckks_relative_error"]


@dataclass
class _EncryptedPack:
    pack_idx: int
    ciphertext: bytes
    weight: float


class PackedCKKSAggregator:
    """Pack-aligned secure aggregation with an optional *real* TenSEAL path.

    Modes
    -----
    use_real_tenseal=False
        Legacy plaintext simulation. Useful only for old experiment
        reproducibility; it must not be described as encrypted aggregation.

    use_real_tenseal=True
        Each selected pack is encrypted with CKKS using a public context.
        The server receives serialized ciphertexts and performs only
        ciphertext/plaintext-scalar operations. The aggregated ciphertext is
        then transferred to a secret-key context for decryption.

    Security-model note
    -------------------
    This single-process research prototype emulates three logical roles:
      1. client: public context, encrypts selected packs;
      2. server: public context only, aggregates ciphertexts;
      3. decryptor/key authority: secret context, decrypts only aggregate packs.

    The server context is explicitly public and does not contain the CKKS
    secret key. Threshold decryption is outside this P0 implementation.
    """

    def __init__(
        self,
        pack_size: int = 4096,
        measured_full_update_mb: float = 92.45,
        use_real_tenseal: bool = False,
        poly_modulus_degree: int = 8192,
        global_scale: float = 2 ** 40,
        coeff_mod_bit_sizes: Sequence[int] = (60, 40, 40, 60),
        strict_real_tenseal: bool = True,
        weighting_mode: str = "server_multiply",
    ):
        self.pack_size = int(pack_size)
        self.measured_full_update_mb = float(measured_full_update_mb)
        self.use_real_tenseal = bool(use_real_tenseal)
        self.poly_modulus_degree = int(poly_modulus_degree)
        self.global_scale = float(global_scale)
        self.coeff_mod_bit_sizes = list(coeff_mod_bit_sizes)
        self.strict_real_tenseal = bool(strict_real_tenseal)
        # Preserve historical experiment semantics by default. New experiments
        # explicitly select client_preweight to avoid multiply/rescale gain bias.
        if weighting_mode not in {"server_multiply", "client_preweight"}:
            raise ValueError("weighting_mode must be server_multiply or client_preweight")
        self.weighting_mode = weighting_mode
        if self.pack_size <= 0:
            raise ValueError("pack_size must be positive")
        if self.use_real_tenseal and self.pack_size > self.poly_modulus_degree // 2:
            raise ValueError("pack_size exceeds CKKS slot capacity")

        self._ts = None
        self._secret_context = None
        self._public_context = None

        if self.use_real_tenseal:
            self._init_real_ckks()

    @property
    def real_ckks_ready(self) -> bool:
        return bool(
            self.use_real_tenseal
            and self._ts is not None
            and self._secret_context is not None
            and self._public_context is not None
        )

    def _init_real_ckks(self) -> None:
        try:
            import tenseal as ts  # type: ignore

            self._ts = ts
            secret_context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree=self.poly_modulus_degree,
                coeff_mod_bit_sizes=self.coeff_mod_bit_sizes,
            )
            secret_context.global_scale = self.global_scale

            # No rotations are required for this P0 aggregation path, so Galois
            # keys are intentionally not generated. Addition and multiplication
            # by a plaintext scalar are sufficient for FedAvg aggregation.
            public_context = secret_context.copy()
            public_context.make_context_public(
                generate_galois_keys=False,
                generate_relin_keys=False,
            )

            # Defensive check: the logical server/client context must not hold
            # the secret key.
            if hasattr(public_context, "has_secret_key") and public_context.has_secret_key():
                raise RuntimeError("Public CKKS context unexpectedly still contains a secret key.")

            self._secret_context = secret_context
            self._public_context = public_context
        except Exception as exc:
            self._ts = None
            self._secret_context = None
            self._public_context = None
            if self.strict_real_tenseal:
                raise RuntimeError(
                    "Real CKKS was requested but TenSEAL could not be initialized. "
                    "Install a compatible TenSEAL build (for example: pip install tenseal) "
                    f"and retry. Original error: {exc}"
                ) from exc
            warnings.warn(
                "TenSEAL unavailable; falling back to plaintext simulation. "
                f"Reason: {exc}"
            )
            self.use_real_tenseal = False

    def _validate_inputs(
        self,
        vectors: List[torch.Tensor],
        weights: List[float],
        selected_indices: List[List[int]],
    ) -> int:
        if not vectors:
            raise ValueError("No vectors to aggregate.")
        if not (len(vectors) == len(weights) == len(selected_indices)):
            raise ValueError("vectors, weights and selected_indices must have equal lengths.")

        length = int(vectors[0].numel())
        for idx, vec in enumerate(vectors):
            if int(vec.numel()) != length:
                raise ValueError(f"Vector {idx} length differs from the first vector.")
            if not bool(torch.isfinite(vec).all()):
                raise ValueError(f"Vector {idx} contains non-finite values.")
        if not all(np.isfinite(w) and w >= 0 for w in weights):
            raise ValueError("weights must be finite and nonnegative")

        n_packs = num_packs(length, self.pack_size)
        for client_idx, selected in enumerate(selected_indices):
            if any(int(p) != p for p in selected) or len(set(selected)) != len(selected):
                raise ValueError("Selected pack indices must be unique integers")
            for pack_idx in selected:
                if int(pack_idx) < 0 or int(pack_idx) >= n_packs:
                    raise ValueError(
                        f"Client {client_idx} selected invalid pack index {pack_idx}; "
                        f"valid range is [0, {n_packs - 1}]."
                    )
        return length

    def _plaintext_reference(
        self,
        vectors: List[torch.Tensor],
        weights: List[float],
        selected_indices: List[List[int]],
    ) -> torch.Tensor:
        """Reference result used only to quantify CKKS numerical error.

        This is an experiment-side benchmark, not the server's production
        aggregation path. The model update returned in real mode comes from
        CKKS decryption, not from this reference tensor.
        """
        length = int(vectors[0].numel())
        ranges = split_pack_ranges(length, self.pack_size)
        reference = torch.zeros(length, dtype=torch.float64)
        for vec, weight, selected in zip(vectors, weights, selected_indices):
            vec_cpu = vec.detach().cpu().double().reshape(-1)
            for pack_idx in selected:
                start, end = ranges[int(pack_idx)]
                reference[start:end] += vec_cpu[start:end] * float(weight)
        return reference.float()

    def _aggregate_plaintext_simulation(
        self,
        vectors: List[torch.Tensor],
        weights: List[float],
        selected_indices: List[List[int]],
    ) -> Dict[str, object]:
        length = self._validate_inputs(vectors, weights, selected_indices)
        reference = self._plaintext_reference(vectors, weights, selected_indices)
        uploaded_counts = [len(s) for s in selected_indices]
        mean_uploaded = float(np.mean(uploaded_counts)) if uploaded_counts else 0.0
        legacy_comm_mb = estimate_ckks_comm_mb(
            length,
            self.pack_size,
            int(round(mean_uploaded)),
            self.measured_full_update_mb,
        )
        return {
            "aggregated": reference,
            "mean_uploaded_packs": mean_uploaded,
            "mean_upload_ratio": mean_uploaded / max(num_packs(length, self.pack_size), 1),
            "mean_comm_MB": legacy_comm_mb,
            "total_comm_MB": legacy_comm_mb * len(vectors),
            "server_to_decryptor_MB": 0.0,
            "ciphertext_bytes_total": 0,
            "used_real_tenseal": False,
            "ckks_relative_error": 0.0,
            "encrypt_time_s": 0.0,
            "aggregate_time_s": 0.0,
            "decrypt_time_s": 0.0,
            "server_has_secret_key": False,
            "communication_metric": "legacy_estimate",
        }

    def _encrypt_selected_packs(
        self,
        vectors: List[torch.Tensor],
        weights: List[float],
        selected_indices: List[List[int]],
    ) -> Tuple[List[List[_EncryptedPack]], List[int], float]:
        assert self._ts is not None and self._public_context is not None
        length = int(vectors[0].numel())
        ranges = split_pack_ranges(length, self.pack_size)

        encrypted_clients: List[List[_EncryptedPack]] = []
        client_upload_bytes: List[int] = []
        start_time = perf_counter()

        for vec, weight, selected in zip(vectors, weights, selected_indices):
            vec_cpu = vec.detach().cpu().double().reshape(-1)
            client_payload: List[_EncryptedPack] = []
            upload_bytes = 0
            for pack_idx in selected:
                p = int(pack_idx)
                start, end = ranges[p]
                plain_values = vec_cpu[start:end]
                if self.weighting_mode == "client_preweight":
                    plain_values = plain_values * float(weight)
                plain_pack = plain_values.tolist()
                encrypted = self._ts.ckks_vector(self._public_context, plain_pack)
                serialized = encrypted.serialize()
                upload_bytes += len(serialized)
                client_payload.append(
                    _EncryptedPack(
                        pack_idx=p,
                        ciphertext=serialized,
                        weight=float(weight),
                    )
                )
            encrypted_clients.append(client_payload)
            client_upload_bytes.append(upload_bytes)

        return encrypted_clients, client_upload_bytes, perf_counter() - start_time

    def _server_aggregate_ciphertexts(
        self,
        encrypted_clients: List[List[_EncryptedPack]],
    ) -> Tuple[Dict[int, bytes], float]:
        """Aggregate with a public context only; no plaintext pack values exist here."""
        assert self._ts is not None and self._public_context is not None
        start_time = perf_counter()
        aggregated: Dict[int, object] = {}

        for client_payload in encrypted_clients:
            for item in client_payload:
                encrypted = self._ts.ckks_vector_from(
                    self._public_context,
                    item.ciphertext,
                )
                # In client_preweight mode the public server performs additions
                # only. This has different error/circuit semantics and must be
                # benchmarked as a distinct protocol, with all wire costs counted.
                weighted = (
                    encrypted if self.weighting_mode == "client_preweight"
                    else encrypted * float(item.weight)
                )
                if item.pack_idx in aggregated:
                    aggregated[item.pack_idx] = aggregated[item.pack_idx] + weighted
                else:
                    aggregated[item.pack_idx] = weighted

        # Serialize at the trust boundary: the decryptor receives only aggregate
        # ciphertexts, never individual client ciphertexts or plaintext updates.
        serialized_aggregates = {
            int(pack_idx): encrypted.serialize()
            for pack_idx, encrypted in aggregated.items()
        }
        return serialized_aggregates, perf_counter() - start_time

    def _decrypt_aggregate_packs(
        self,
        aggregated_ciphertexts: Dict[int, bytes],
        vector_length: int,
    ) -> Tuple[torch.Tensor, float, int]:
        assert self._ts is not None and self._secret_context is not None
        ranges = split_pack_ranges(vector_length, self.pack_size)
        out = torch.zeros(vector_length, dtype=torch.float64)
        start_time = perf_counter()
        server_to_decryptor_bytes = 0

        for pack_idx, serialized in aggregated_ciphertexts.items():
            server_to_decryptor_bytes += len(serialized)
            encrypted = self._ts.ckks_vector_from(
                self._secret_context,
                serialized,
            )
            decoded = encrypted.decrypt()
            start, end = ranges[int(pack_idx)]
            expected_len = end - start
            if len(decoded) < expected_len:
                raise RuntimeError(
                    f"Decrypted pack {pack_idx} has length {len(decoded)}, "
                    f"expected at least {expected_len}."
                )
            out[start:end] = torch.tensor(decoded[:expected_len], dtype=torch.float64)

        return out.float(), perf_counter() - start_time, server_to_decryptor_bytes

    def aggregate_sparse_vectors(
        self,
        vectors: List[torch.Tensor],
        weights: List[float],
        selected_indices: List[List[int]],
        *,
        client_ids: Optional[List[str]] = None,
        round_index: Optional[int] = None,
        upload_authenticator: Optional[Callable[..., Dict[str, object]]] = None,
    ) -> Dict[str, object]:
        """Aggregate selected packs and return the aggregate plus measurements.

        In real CKKS mode, ``aggregated`` is the *decrypted CKKS aggregate* and
        is the tensor that should be used to update the global model.
        """
        length = self._validate_inputs(vectors, weights, selected_indices)

        if not self.use_real_tenseal:
            return self._aggregate_plaintext_simulation(vectors, weights, selected_indices)
        if not self.real_ckks_ready:
            raise RuntimeError("Real CKKS mode is enabled but the TenSEAL contexts are not ready.")

        plaintext_reference = self._plaintext_reference(vectors, weights, selected_indices)

        encrypted_clients, client_upload_bytes, encrypt_time_s = self._encrypt_selected_packs(
            vectors,
            weights,
            selected_indices,
        )
        # V7 diagnostic metadata: exact serialized bytes per selected pack and client.
        # This does not alter the cryptographic path; it only exposes measurements
        # already available at the client/server trust boundary for sensitivity maps.
        client_pack_ciphertext_bytes = [
            {int(item.pack_idx): int(len(item.ciphertext)) for item in client_payload}
            for client_payload in encrypted_clients
        ]

        auth_info: Dict[str, object] = {}
        if upload_authenticator is not None:
            if client_ids is None or round_index is None:
                raise ValueError(
                    "client_ids and round_index are required when upload_authenticator is provided"
                )
            if len(client_ids) != len(encrypted_clients):
                raise ValueError("client_ids must align with encrypted client payloads")
            # Authentication happens at the trust boundary, after the client-side
            # ciphertexts exist but before the public server aggregates them.
            auth_info = dict(
                upload_authenticator(
                    round_index=int(round_index),
                    client_ids=[str(x) for x in client_ids],
                    encrypted_clients=encrypted_clients,
                )
            )

        aggregated_ciphertexts, aggregate_time_s = self._server_aggregate_ciphertexts(
            encrypted_clients
        )
        decrypted_aggregate, decrypt_time_s, server_to_decryptor_bytes = self._decrypt_aggregate_packs(
            aggregated_ciphertexts,
            length,
        )

        uploaded_counts = [len(s) for s in selected_indices]
        mean_uploaded = float(np.mean(uploaded_counts)) if uploaded_counts else 0.0
        total_upload_bytes = int(sum(client_upload_bytes))
        mean_client_bytes = float(np.mean(client_upload_bytes)) if client_upload_bytes else 0.0

        server_has_secret_key = False
        if hasattr(self._public_context, "has_secret_key"):
            server_has_secret_key = bool(self._public_context.has_secret_key())

        error_measurements = _l2_error_measurements(plaintext_reference, decrypted_aggregate)

        return {
            "aggregated": decrypted_aggregate,
            # Research-only diagnostic. This tensor is computed outside the
            # production trust path and is never needed by the public server.
            # V10 uses it only to compare the one-step model utility of the
            # plaintext sparse aggregate with the decrypted CKKS aggregate.
            "_diagnostic_plaintext_reference": plaintext_reference.detach().cpu().float().clone(),
            "mean_uploaded_packs": mean_uploaded,
            "mean_upload_ratio": mean_uploaded / max(num_packs(length, self.pack_size), 1),
            "mean_comm_MB": mean_client_bytes / (1024.0 ** 2),
            "total_comm_MB": total_upload_bytes / (1024.0 ** 2),
            "server_to_decryptor_MB": server_to_decryptor_bytes / (1024.0 ** 2),
            "ciphertext_bytes_total": total_upload_bytes,
            "client_upload_bytes": [int(x) for x in client_upload_bytes],
            "client_pack_ciphertext_bytes": client_pack_ciphertext_bytes,
            "used_real_tenseal": True,
            **error_measurements,
            "encrypt_time_s": float(encrypt_time_s),
            "aggregate_time_s": float(aggregate_time_s),
            "decrypt_time_s": float(decrypt_time_s),
            "server_has_secret_key": server_has_secret_key,
            "communication_metric": "serialized_ciphertext_bytes",
            "weighting_mode": self.weighting_mode,
            **auth_info,
        }
