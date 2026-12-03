"""Authenticated adapter between research-owned coordinate layouts and secure transport.

This module deliberately does not select coordinates, sparsify updates, or implement
error feedback.  It accepts an already frozen coordinate layout and encoded vector,
then binds their semantics to the ML-DSA/ML-KEM/AES-GCM/CKKS transport path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from numbers import Integral
import struct
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from crypto.ckks_context import CKKSParameters, EncryptedPackedVector
from crypto.secure_aggregation import (
    ExpectedEncryptedPayload,
    SecureAggregationClient,
    SecureAggregationServer,
    SecureClientUpload,
)


TRANSPORT_BINDING_PROTOCOL = "securefl-coordinate-bound-upload/2"


def _require_integer(value: object, name: str, *, minimum: int = 0) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _require_sha256(value: object, name: str) -> str:
    digest = str(value)
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return digest


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def sha256_canonical(value: object) -> str:
    """Return a stable identity for a JSON-compatible effective configuration."""
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def coordinate_mapping_sha256(coordinates: Sequence[int]) -> str:
    """Hash the complete ordered mapping, not merely its length or budget."""
    raw_values = tuple(coordinates)
    if any(not isinstance(index, Integral) or isinstance(index, bool) for index in raw_values):
        raise ValueError("Coordinate indices must be integers")
    values = tuple(int(index) for index in raw_values)
    payload = bytearray(b"securefl-coordinate-map/uint64be/v1\0")
    payload.extend(struct.pack(">Q", len(values)))
    for index in values:
        if index < 0:
            raise ValueError("Coordinate indices must be non-negative")
        payload.extend(struct.pack(">Q", index))
    return hashlib.sha256(bytes(payload)).hexdigest()


def ckks_parameters_sha256(parameters: CKKSParameters) -> str:
    return sha256_canonical(
        {
            "poly_modulus_degree": int(parameters.poly_modulus_degree),
            "coeff_mod_bit_sizes": [int(value) for value in parameters.coeff_mod_bit_sizes],
            "global_scale_hex": float(parameters.global_scale).hex(),
        }
    )


@dataclass(frozen=True)
class TransportLayoutBinding:
    layout_id: str
    coordinate_mapping_sha256: str
    original_length: int
    encoded_length: int
    pack_size: int
    effective_config_sha256: str
    run_identity_sha256: str
    ckks_parameters_sha256: str
    ckks_public_context_sha256: str = ""
    support_index_space: str = "encoded_vector"
    protocol: str = TRANSPORT_BINDING_PROTOCOL

    @classmethod
    def from_coordinates(
        cls,
        *,
        layout_id: str,
        coordinates: Sequence[int],
        original_length: int,
        pack_size: int,
        effective_config_sha256: str,
        run_identity_sha256: str,
        ckks_parameters: CKKSParameters = CKKSParameters(),
        ckks_public_context_sha256: Optional[str] = None,
    ) -> "TransportLayoutBinding":
        raw_coordinates = tuple(coordinates)
        if any(
            not isinstance(index, Integral) or isinstance(index, bool)
            for index in raw_coordinates
        ):
            raise ValueError("Coordinate indices must be integers")
        ordered = tuple(int(index) for index in raw_coordinates)
        if not layout_id:
            raise ValueError("layout_id must not be empty")
        actual_original_length = _require_integer(
            original_length, "original_length", minimum=1
        )
        if not ordered:
            raise ValueError("Coordinate mapping must not be empty")
        if len(set(ordered)) != len(ordered):
            raise ValueError("Coordinate mapping contains duplicate indices")
        if any(index >= actual_original_length for index in ordered):
            raise ValueError("Coordinate mapping exceeds original vector length")
        actual_pack_size = _require_integer(pack_size, "pack_size", minimum=1)
        if actual_pack_size > ckks_parameters.max_pack_size:
            raise ValueError("Invalid CKKS pack size")
        for name, digest in (
            ("effective_config_sha256", effective_config_sha256),
            ("run_identity_sha256", run_identity_sha256),
        ):
            _require_sha256(digest, name)
        context_digest = (
            ""
            if ckks_public_context_sha256 is None
            else _require_sha256(
                ckks_public_context_sha256, "ckks_public_context_sha256"
            )
        )
        return cls(
            layout_id=str(layout_id),
            coordinate_mapping_sha256=coordinate_mapping_sha256(ordered),
            original_length=actual_original_length,
            encoded_length=len(ordered),
            pack_size=actual_pack_size,
            effective_config_sha256=effective_config_sha256,
            run_identity_sha256=run_identity_sha256,
            ckks_parameters_sha256=ckks_parameters_sha256(ckks_parameters),
            ckks_public_context_sha256=context_digest,
        )

    def canonical_bytes(self) -> bytes:
        return _canonical_json(asdict(self))


@dataclass(frozen=True)
class ClientUploadBinding:
    layout: TransportLayoutBinding
    client_id: int
    round_id: int
    weight_hex: str
    selected_pack_indices: Tuple[int, ...]

    @classmethod
    def create(
        cls,
        layout: TransportLayoutBinding,
        *,
        client_id: int,
        round_id: int,
        weight: float,
        selected_pack_indices: Optional[Iterable[int]],
    ) -> "ClientUploadBinding":
        if isinstance(weight, bool):
            raise ValueError("Aggregation weight must be finite and positive")
        numeric_weight = float(weight)
        if not math.isfinite(numeric_weight) or numeric_weight <= 0.0:
            raise ValueError("Aggregation weight must be finite and positive")
        pack_count = int(math.ceil(layout.encoded_length / layout.pack_size))
        selected = (
            tuple(range(pack_count))
            if selected_pack_indices is None
            else cls._validate_selected_packs(selected_pack_indices)
        )
        if not selected:
            raise ValueError("At least one CKKS pack must be selected")
        if any(index < 0 or index >= pack_count for index in selected):
            raise ValueError("Selected CKKS pack index is out of range")
        return cls(
            layout=layout,
            client_id=_require_integer(client_id, "client_id"),
            round_id=_require_integer(round_id, "round_id"),
            weight_hex=numeric_weight.hex(),
            selected_pack_indices=selected,
        )

    @staticmethod
    def _validate_selected_packs(values: Iterable[int]) -> Tuple[int, ...]:
        raw = tuple(values)
        if any(not isinstance(index, Integral) or isinstance(index, bool) for index in raw):
            raise ValueError("Selected CKKS pack indices must be integers")
        selected = tuple(int(index) for index in raw)
        if len(selected) != len(set(selected)):
            raise ValueError("Duplicate selected CKKS pack index")
        return tuple(sorted(selected))

    def canonical_bytes(self) -> bytes:
        payload = asdict(self)
        payload["selected_pack_indices"] = list(self.selected_pack_indices)
        return _canonical_json(payload)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


class SecureTransportAdapter:
    """Fail-closed binding and accounting around existing secure aggregation."""

    def __init__(
        self,
        server: SecureAggregationServer,
        clients: Mapping[int, SecureAggregationClient],
        layout: TransportLayoutBinding,
    ):
        self.server = server
        self.clients = {
            _require_integer(key, "client registry id"): value
            for key, value in clients.items()
        }
        if not self.clients:
            raise ValueError("Secure transport adapter requires at least one client")
        if layout.protocol != TRANSPORT_BINDING_PROTOCOL:
            raise ValueError("Unsupported secure transport binding protocol")
        if not layout.layout_id:
            raise ValueError("layout_id must not be empty")
        original_length = _require_integer(
            layout.original_length, "original_length", minimum=1
        )
        encoded_length = _require_integer(
            layout.encoded_length, "encoded_length", minimum=1
        )
        pack_size = _require_integer(layout.pack_size, "pack_size", minimum=1)
        if encoded_length > original_length:
            raise ValueError("encoded_length exceeds original_length")
        if pack_size > server.ckks_parameters.max_pack_size:
            raise ValueError("Invalid CKKS pack size")
        _require_sha256(layout.coordinate_mapping_sha256, "coordinate_mapping_sha256")
        _require_sha256(layout.effective_config_sha256, "effective_config_sha256")
        _require_sha256(layout.run_identity_sha256, "run_identity_sha256")
        _require_sha256(layout.ckks_parameters_sha256, "ckks_parameters_sha256")
        if layout.support_index_space != "encoded_vector":
            raise ValueError("Secure transport adapter requires encoded_vector support")
        expected_parameters = ckks_parameters_sha256(server.ckks_parameters)
        if layout.ckks_parameters_sha256 != expected_parameters:
            raise ValueError("Layout CKKS parameters do not match the aggregation server")
        context_digest = server.ckks_public_context_sha256
        if layout.ckks_public_context_sha256:
            _require_sha256(
                layout.ckks_public_context_sha256, "ckks_public_context_sha256"
            )
            if layout.ckks_public_context_sha256 != context_digest:
                raise ValueError("Layout CKKS public context does not match the server")
        else:
            layout = replace(layout, ckks_public_context_sha256=context_digest)
        for registered_id, client in self.clients.items():
            if not isinstance(client.client_id, Integral) or isinstance(
                client.client_id, bool
            ) or int(client.client_id) != registered_id:
                raise ValueError("Secure transport client registry identity mismatch")
            if client.pack_size != layout.pack_size:
                raise ValueError("Layout pack size does not match secure transport client")
            if ckks_parameters_sha256(client.ckks_parameters) != layout.ckks_parameters_sha256:
                raise ValueError("Layout CKKS parameters do not match secure transport client")
            if client.ckks_public_context_sha256 != context_digest:
                raise ValueError("Secure transport client/server public contexts differ")
        self.layout = layout

    def prepare_upload(
        self,
        client_id: int,
        encoded_update: Sequence[float],
        *,
        round_id: int,
        weight: float,
        selected_pack_indices: Optional[Iterable[int]] = None,
    ) -> Tuple[SecureClientUpload, Dict[str, object]]:
        client_id = _require_integer(client_id, "client_id")
        if client_id not in self.clients:
            raise ValueError("Unknown secure transport client")
        values = np.asarray(encoded_update, dtype=np.float64).reshape(-1)
        if values.size != self.layout.encoded_length:
            raise ValueError("Encoded update length does not match authenticated layout")
        if not np.all(np.isfinite(values)):
            raise ValueError("Encoded update contains NaN or infinity")
        binding = ClientUploadBinding.create(
            self.layout,
            client_id=client_id,
            round_id=round_id,
            weight=weight,
            selected_pack_indices=selected_pack_indices,
        )
        upload, metrics = self.clients[client_id].prepare_upload(
            values,
            round_id=round_id,
            weight=weight,
            selected_pack_indices=binding.selected_pack_indices,
            authenticated_binding=binding.canonical_bytes(),
        )
        return upload, {
            **metrics,
            "transport_binding_sha256": binding.sha256,
            "coordinate_mapping_sha256": self.layout.coordinate_mapping_sha256,
            "support_index_space": self.layout.support_index_space,
            "selected_pack_count": len(binding.selected_pack_indices),
            "selected_pack_indices": list(binding.selected_pack_indices),
            "client_id": client_id,
            "round_id": int(round_id),
            "weight_hex": float(weight).hex(),
            "session_id": upload.session_id,
            "sequence": int(upload.sequence),
            "original_length": self.layout.original_length,
            "encoded_length": self.layout.encoded_length,
            "pack_size": self.layout.pack_size,
            "effective_config_sha256": self.layout.effective_config_sha256,
            "run_identity_sha256": self.layout.run_identity_sha256,
            "ckks_parameters_sha256": self.layout.ckks_parameters_sha256,
            "ckks_public_context_sha256": self.layout.ckks_public_context_sha256,
        }

    def aggregate_round(
        self,
        uploads: Sequence[SecureClientUpload],
        *,
        round_id: int,
        weights: Mapping[int, float],
        selected_pack_indices: Optional[Mapping[int, Iterable[int]]] = None,
    ) -> Tuple[EncryptedPackedVector, Dict[str, object]]:
        selected_by_client = selected_pack_indices or {}
        upload_ids = [int(upload.client_id) for upload in uploads]
        if len(upload_ids) != len(set(upload_ids)):
            raise ValueError("Duplicate client in secure transport cohort")
        if set(upload_ids) != {int(client_id) for client_id in weights}:
            raise ValueError("Expected weight cohort does not match upload cohort")
        if selected_pack_indices is not None and set(upload_ids) != {
            int(client_id) for client_id in selected_by_client
        }:
            raise ValueError("Expected support cohort does not match upload cohort")
        expected: Dict[int, bytes] = {}
        expected_payloads: Dict[int, ExpectedEncryptedPayload] = {}
        for upload in uploads:
            client_id = int(upload.client_id)
            if client_id not in weights:
                raise ValueError("Missing expected aggregation weight for client")
            binding = ClientUploadBinding.create(
                self.layout,
                client_id=client_id,
                round_id=round_id,
                weight=weights[client_id],
                selected_pack_indices=selected_by_client.get(client_id),
            )
            expected[client_id] = binding.canonical_bytes()
            expected_payloads[client_id] = ExpectedEncryptedPayload(
                vector_length=self.layout.encoded_length,
                pack_size=self.layout.pack_size,
                pack_indices=binding.selected_pack_indices,
            )
        aggregate, metrics = self.server.aggregate_round(
            list(uploads),
            round_id=round_id,
            expected_bindings=expected,
            expected_payloads=expected_payloads,
        )
        return aggregate, {
            **metrics,
            "coordinate_mapping_sha256": self.layout.coordinate_mapping_sha256,
            "effective_config_sha256": self.layout.effective_config_sha256,
            "run_identity_sha256": self.layout.run_identity_sha256,
            "ckks_parameters_sha256": self.layout.ckks_parameters_sha256,
            "ckks_public_context_sha256": self.layout.ckks_public_context_sha256,
            "encoded_length": self.layout.encoded_length,
            "pack_size": self.layout.pack_size,
            "total_pack_count": int(
                math.ceil(self.layout.encoded_length / self.layout.pack_size)
            ),
            "support_index_space": self.layout.support_index_space,
        }


def plaintext_weighted_encoded_sum(
    updates: Mapping[int, Sequence[float]], weights: Mapping[int, float]
) -> np.ndarray:
    """Reference oracle used by acceptance tests; no research policy lives here."""
    if not updates:
        raise ValueError("No plaintext updates")
    result: Optional[np.ndarray] = None
    for client_id, update in updates.items():
        if client_id not in weights:
            raise ValueError("Missing plaintext aggregation weight")
        weight = float(weights[client_id])
        values = np.asarray(update, dtype=np.float64).reshape(-1)
        if not math.isfinite(weight) or weight <= 0 or not np.all(np.isfinite(values)):
            raise ValueError("Invalid plaintext aggregation input")
        if result is None:
            result = np.zeros_like(values)
        if values.shape != result.shape:
            raise ValueError("Plaintext updates have inconsistent shapes")
        result += values * weight
    assert result is not None
    return result
