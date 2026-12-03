"""Real TenSEAL CKKS packing, serialization, aggregation, and decryption."""

from dataclasses import dataclass
import hashlib
import math
from numbers import Integral
import struct
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


_MAGIC = b"CKP1"
_HEADER = struct.Struct(">4sIII")
_PACK_HEADER = struct.Struct(">II")


def _tenseal():
    try:
        import tenseal as ts
    except ImportError as exc:  # pragma: no cover - exercised without extras
        raise RuntimeError(
            "TenSEAL is unavailable. Install requirements-crypto.txt."
        ) from exc
    return ts


@dataclass(frozen=True)
class CKKSParameters:
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: Sequence[int] = (60, 40, 40, 60)
    global_scale: float = 2**40

    @property
    def max_pack_size(self) -> int:
        return self.poly_modulus_degree // 2


@dataclass(frozen=True)
class EncryptedPackedVector:
    vector_length: int
    pack_size: int
    packs: Mapping[int, bytes]

    def serialize(self) -> bytes:
        output = bytearray(_HEADER.pack(_MAGIC, self.vector_length, self.pack_size, len(self.packs)))
        for pack_index, payload in sorted(self.packs.items()):
            output.extend(_PACK_HEADER.pack(int(pack_index), len(payload)))
            output.extend(payload)
        return bytes(output)

    @classmethod
    def deserialize(cls, wire: bytes) -> "EncryptedPackedVector":
        if len(wire) < _HEADER.size:
            raise ValueError("Encrypted CKKS vector is truncated")
        magic, vector_length, pack_size, pack_count = _HEADER.unpack_from(wire)
        if magic != _MAGIC:
            raise ValueError("Invalid encrypted CKKS vector magic/version")
        offset = _HEADER.size
        packs: Dict[int, bytes] = {}
        max_packs = int(math.ceil(vector_length / pack_size)) if pack_size else 0
        for _ in range(pack_count):
            if offset + _PACK_HEADER.size > len(wire):
                raise ValueError("Encrypted CKKS pack header is truncated")
            pack_index, payload_len = _PACK_HEADER.unpack_from(wire, offset)
            offset += _PACK_HEADER.size
            if pack_index >= max_packs or pack_index in packs:
                raise ValueError("Invalid or duplicate CKKS pack index")
            if offset + payload_len > len(wire):
                raise ValueError("Encrypted CKKS pack payload is truncated")
            packs[pack_index] = wire[offset : offset + payload_len]
            offset += payload_len
        if offset != len(wire):
            raise ValueError("Trailing bytes in encrypted CKKS vector")
        return cls(vector_length, pack_size, packs)


class CKKSKeyOwner:
    """Own the CKKS secret key and authorize final aggregate decryption."""

    def __init__(self, parameters: CKKSParameters = CKKSParameters()):
        ts = _tenseal()
        self.parameters = parameters
        self._private_context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=parameters.poly_modulus_degree,
            coeff_mod_bit_sizes=list(parameters.coeff_mod_bit_sizes),
        )
        self._private_context.global_scale = parameters.global_scale

    def public_context_bytes(self) -> bytes:
        """Serialize encryption parameters and public key, never the secret key."""
        return self._private_context.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=False,
            save_relin_keys=False,
        )

    def decrypt(self, encrypted: EncryptedPackedVector) -> np.ndarray:
        ts = _tenseal()
        result = np.zeros(encrypted.vector_length, dtype=np.float64)
        for pack_index, payload in encrypted.packs.items():
            start = pack_index * encrypted.pack_size
            end = min(start + encrypted.pack_size, encrypted.vector_length)
            values = ts.ckks_vector_from(self._private_context, payload).decrypt()
            result[start:end] = np.asarray(values[: end - start], dtype=np.float64)
        return result


class CKKSPublicEngine:
    """Encrypt updates and aggregate ciphertexts using a public-only context."""

    def __init__(self, public_context: bytes, parameters: CKKSParameters = CKKSParameters()):
        ts = _tenseal()
        self.parameters = parameters
        self.public_context_sha256 = hashlib.sha256(bytes(public_context)).hexdigest()
        self._context = ts.context_from(public_context)
        if self._context.has_secret_key():
            raise ValueError("Public CKKS context unexpectedly contains a secret key")

    def encrypt(
        self,
        vector: Sequence[float],
        selected_pack_indices: Optional[Iterable[int]] = None,
        scale: float = 1.0,
        pack_size: Optional[int] = None,
    ) -> EncryptedPackedVector:
        ts = _tenseal()
        values = np.asarray(vector, dtype=np.float64).reshape(-1)
        actual_pack_size = int(pack_size or self.parameters.max_pack_size)
        if actual_pack_size <= 0 or actual_pack_size > self.parameters.max_pack_size:
            raise ValueError(
                f"pack_size must be in [1, {self.parameters.max_pack_size}]"
            )
        total_packs = int(math.ceil(values.size / actual_pack_size))
        if selected_pack_indices is None:
            selected = list(range(total_packs))
        else:
            raw_selected = list(selected_pack_indices)
            if any(not isinstance(index, Integral) or isinstance(index, bool) for index in raw_selected):
                raise ValueError("Selected CKKS pack indices must be integers")
            selected = [int(index) for index in raw_selected]
            if len(selected) != len(set(selected)):
                raise ValueError("Duplicate selected CKKS pack index")
            selected.sort()
        if any(index < 0 or index >= total_packs for index in selected):
            raise ValueError("Selected CKKS pack index is out of range")
        packs: Dict[int, bytes] = {}
        for pack_index in selected:
            start = pack_index * actual_pack_size
            end = min(start + actual_pack_size, values.size)
            encrypted = ts.ckks_vector(self._context, (values[start:end] * float(scale)).tolist())
            packs[pack_index] = encrypted.serialize()
        return EncryptedPackedVector(int(values.size), actual_pack_size, packs)

    def aggregate(self, encrypted_vectors: List[EncryptedPackedVector]) -> EncryptedPackedVector:
        if not encrypted_vectors:
            raise ValueError("No encrypted vectors to aggregate")
        ts = _tenseal()
        first = encrypted_vectors[0]
        for encrypted in encrypted_vectors[1:]:
            if (
                encrypted.vector_length != first.vector_length
                or encrypted.pack_size != first.pack_size
            ):
                raise ValueError("All encrypted vectors must use the same shape and pack size")

        grouped: Dict[int, List[bytes]] = {}
        for encrypted in encrypted_vectors:
            for pack_index, payload in encrypted.packs.items():
                grouped.setdefault(pack_index, []).append(payload)

        aggregated: Dict[int, bytes] = {}
        for pack_index, payloads in grouped.items():
            accumulator = ts.ckks_vector_from(self._context, payloads[0])
            for payload in payloads[1:]:
                accumulator += ts.ckks_vector_from(self._context, payload)
            aggregated[pack_index] = accumulator.serialize()
        return EncryptedPackedVector(first.vector_length, first.pack_size, aggregated)
