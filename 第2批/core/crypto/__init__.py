# Research CKKS aggregation + PQ-authenticated control plane
from .ckks_aggregation import PackedCKKSAggregator, estimate_ckks_comm_mb
from .pqc_fl_integration import PQCFLControlPlane, PQCIntegrationStats

# Formal secure-transport branch contributed by the team:
# real TenSEAL public-context CKKS + ML-KEM-768 + HKDF-SHA256 + AES-256-GCM.
from .ckks_context import CKKSKeyOwner, CKKSParameters, CKKSPublicEngine, EncryptedPackedVector
from .ml_kem import MLKEMKeyPair, generate_keypair
from .secure_aggregation import (
    ExpectedEncryptedPayload,
    SecureAggregationClient,
    SecureAggregationServer,
    SecureClientUpload,
    establish_authenticated_secure_aggregation,
)

__all__ = [
    "PackedCKKSAggregator", "estimate_ckks_comm_mb",
    "PQCFLControlPlane", "PQCIntegrationStats",
    "CKKSKeyOwner", "CKKSParameters", "CKKSPublicEngine", "EncryptedPackedVector",
    "MLKEMKeyPair", "generate_keypair",
    "SecureAggregationClient", "SecureAggregationServer", "SecureClientUpload",
    "ExpectedEncryptedPayload",
    "establish_authenticated_secure_aggregation",
]
