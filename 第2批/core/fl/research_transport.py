"""Research-owned training bridge to the teammate-owned SCU3 adapter.

This driver runs logical roles in one process. It is not a hardened service or
the final system security acceptance. Known adapter gaps remain separately tracked.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from crypto.ckks_context import CKKSParameters, CKKSKeyOwner
from crypto.secure_aggregation import SecureClientUpload, establish_authenticated_secure_aggregation
from .secure_transport_adapter import SecureTransportAdapter, TransportLayoutBinding, sha256_canonical
from .raw_observation import observe_aggregate


def uses_scu3(config, *, method, use_ckks, use_pqc):
    setting = config.get("research_transport")
    if setting is None:
        return False
    if setting != {"backend": "scu3"}:
        raise ValueError("research_transport must be exactly {'backend': 'scu3'}")
    if not (use_ckks and use_pqc):
        raise ValueError("SCU3 research transport requires real CKKS and PQC")
    if method not in {"balanced", "balanced_ef"} or config.get("public_coordinates") is None:
        raise ValueError("SCU3 research transport requires fixed public coordinate baselines")
    if config.get("support_policy") is not None:
        raise ValueError("SCU3 public coordinates cannot use another support controller")
    if config.get("research_diagnostics", {}).get("shadow_plaintext_update_loss", False):
        raise ValueError("SCU3 does not support shadow loss diagnostics")
    if config.get("ckks", {}).get("weighting_mode") != "client_preweight":
        raise ValueError("SCU3 requires explicit client_preweight (inside encryption, exactly once)")
    return True


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _append_jsonl(path, value):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with path.open("ab", buffering=0) as handle:
        handle.write(payload)
        os.fsync(handle.fileno())


class ResearchSCU3Aggregator:
    weighting_mode = "client_preweight"

    def __init__(self, *, client_ids, pack_size, parameters, effective, run_identity, server_id,
                 cost_ledger_path=None, attempt_id=None):
        started = perf_counter()
        self.pack_size = int(pack_size)
        self.parameters = CKKSParameters(**parameters)
        if not 0 < self.pack_size <= self.parameters.max_pack_size:
            raise ValueError("Pack size exceeds actual CKKS slots")
        self.effective = effective
        self.run_identity_sha256 = sha256_canonical(run_identity)
        self.cost_ledger_path = Path(cost_ledger_path) if cost_ledger_path is not None else None
        self.attempt_id = str(attempt_id) if attempt_id is not None else None
        self.owner = CKKSKeyOwner(self.parameters)
        context = self.owner.public_context_bytes()
        self.public_context_sha256 = hashlib.sha256(context).hexdigest()
        self.server, self.clients, self.handshake_stats = establish_authenticated_secure_aggregation(
            client_ids, context, pack_size=self.pack_size,
            ckks_parameters=self.parameters, server_id=server_id)
        # Key-owner -> all clients plus logical coordinator, counted per recipient.
        self.context_distribution_bytes = len(context) * (len(self.clients) + 1)
        self.setup_wall_time_s = perf_counter() - started
        self.setup_pending = True
        self.codec = None
        self.last_round = 0
        if self.server._ckks._context.has_secret_key():
            raise RuntimeError("Coordinator context contains a private key")
        context_receipts = [
            {
                "message_type": "ckks_public_context_distribution",
                "direction": "key_owner_to_recipient",
                "sender_role": "ckks_key_owner", "receiver_role": f"client:{cid}",
                "client_id": str(cid),
                "session_id": getattr(getattr(self.clients[int(cid)], "_session", None), "session_id", None),
                "serialized_bytes": len(context),
                "serialized_sha256": self.public_context_sha256,
                "measurement_kind": "application_serialized",
            }
            for cid in self.clients
        ]
        context_receipts.append({
            "message_type": "ckks_public_context_distribution",
            "direction": "key_owner_to_aggregator",
            "sender_role": "ckks_key_owner", "receiver_role": "aggregator",
            "client_id": None, "session_id": None,
            "serialized_bytes": len(context),
            "serialized_sha256": self.public_context_sha256,
            "measurement_kind": "application_serialized",
        })
        self.setup_receipts = [*self.handshake_stats.handshake_receipts, *context_receipts]
        _append_jsonl(self.cost_ledger_path, {
            "schema": "securefl_cost_event_v1", "event": "secure_setup",
            "created_utc": _utc_now(), "run_identity_sha256": self.run_identity_sha256,
            "attempt_id": self.attempt_id,
            "outcome": "committed", "message_receipts": self.setup_receipts,
            "timing": {"stage": "secure_setup", "duration_s": self.setup_wall_time_s,
                       "timer": "perf_counter", "gpu_synchronized": False},
            "scope": "single_process_application_serialization; not network traffic",
        })

    def set_layout(self, codec):
        if codec is None:
            raise ValueError("SCU3 requires the current public coordinate codec")
        self.codec = codec

    def aggregate_sparse_vectors(self, vectors, weights, selected_indices, *, client_ids,
                                 round_index, upload_authenticator=None):
        if upload_authenticator is not None:
            raise ValueError("Legacy HMAC callback cannot wrap SCU3")
        codec = self.codec
        if codec is None:
            raise ValueError("Missing current layout")
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index <= self.last_round:
            raise ValueError("Research bridge requires increasing integer rounds")
        ids = [int(cid) for cid in client_ids]
        if not vectors or not (len(vectors) == len(weights) == len(selected_indices) == len(ids)):
            raise ValueError("Cohort lengths differ")
        if len(set(ids)) != len(ids) or any(cid not in self.clients for cid in ids):
            raise ValueError("Duplicate or unknown client")
        if not all(math.isfinite(float(w)) and float(w) > 0 for w in weights):
            raise ValueError("Weights must be finite and positive")
        if not math.isclose(sum(weights), 1., rel_tol=0, abs_tol=1e-12):
            raise ValueError("Weights must already be normalized by active sample mass")
        expected_packs = list(range(math.ceil(codec.output_length / self.pack_size)))
        for vec, selected in zip(vectors, selected_indices):
            if vec.ndim != 1 or vec.numel() != codec.output_length or not torch.isfinite(vec).all():
                raise ValueError("Invalid encoded vector")
            if list(selected) != expected_packs:
                raise ValueError("Public coordinate bridge sends all encoded packs in order")
        layout = TransportLayoutBinding.from_coordinates(
            layout_id=self.effective["config"]["public_coordinates"]["kind"],
            coordinates=codec.indices.tolist(), original_length=codec.length,
            pack_size=self.pack_size, ckks_parameters=self.parameters,
            ckks_public_context_sha256=self.public_context_sha256,
            effective_config_sha256=sha256_canonical({"effective": self.effective,
                                                     "actual_public_context_sha256": self.public_context_sha256}),
            run_identity_sha256=self.run_identity_sha256)
        adapter = SecureTransportAdapter(self.server, self.clients, layout)
        uploads, client_metrics, upload_receipts = [], [], []
        aggregate_receipt = None

        def record_failure(exc):
            receipts = [*upload_receipts]
            if aggregate_receipt is not None:
                receipts.append(aggregate_receipt)
            _append_jsonl(self.cost_ledger_path, {
                "schema": "securefl_cost_event_v1", "event": "secure_round",
                "created_utc": _utc_now(), "run_identity_sha256": self.run_identity_sha256,
                "attempt_id": getattr(self, "attempt_id", None),
                "round": int(round_index), "outcome": "rejected_or_uncommitted",
                "message_receipts": receipts,
                "failure": f"{type(exc).__name__}: {exc}",
                "scope": "bytes already serialized before rejection; not network traffic",
            })

        try:
            for cid, vec, weight in zip(ids, vectors, weights):
                # No caller-side preweighting. Client.prepare_upload encrypts scale=weight.
                upload, metric = adapter.prepare_upload(cid, vec.detach().cpu().double().numpy(),
                                                        round_id=round_index, weight=float(weight))
                wire = upload.serialize()
                if wire[:4] != b"SCU3" or len(wire) != int(metric["upload_bytes"]):
                    raise RuntimeError("Invalid actual SCU3 serialization/accounting")
                uploads.append(SecureClientUpload.deserialize(wire))
                client_metrics.append({**metric, "weight": float(weight), "sequence": upload.sequence,
                                       "session_id": upload.session_id,
                                       "serialized_sha256": hashlib.sha256(wire).hexdigest(),
                                       "direction": "client_to_aggregator"})
                upload_receipts.append({
                    "message_type": "secure_client_upload",
                    "direction": "client_to_aggregator",
                    "sender_role": f"client:{cid}", "receiver_role": "aggregator",
                    "client_id": str(cid), "round": int(round_index),
                    "session_id": upload.session_id, "sequence": int(upload.sequence),
                    "serialized_bytes": len(wire),
                    "serialized_sha256": hashlib.sha256(wire).hexdigest(),
                    "measurement_kind": "application_serialized",
                })
        except Exception as exc:
            record_failure(exc)
            raise
        try:
            encrypted, server_metric = adapter.aggregate_round(
                uploads, round_id=round_index, weights=dict(zip(ids, map(float, weights))))
        except Exception as exc:
            record_failure(exc)
            raise
        if encrypted.vector_length != codec.output_length or encrypted.pack_size != self.pack_size or sorted(encrypted.packs) != expected_packs:
            exc = RuntimeError("Aggregate structure differs from the research layout")
            record_failure(exc)
            raise exc
        try:
            aggregate_wire = encrypted.serialize()
            aggregate_receipt = {
                "message_type": "aggregate_ciphertext_to_key_owner",
                "direction": "aggregator_to_key_owner",
                "sender_role": "aggregator", "receiver_role": "ckks_key_owner",
                "client_id": None, "round": int(round_index), "session_id": None,
                "serialized_bytes": len(aggregate_wire),
                "serialized_sha256": hashlib.sha256(aggregate_wire).hexdigest(),
                "measurement_kind": "application_serialized",
            }
            decrypt_started = perf_counter()
            decoded = self.owner.decrypt(encrypted)
            decrypt_s = perf_counter() - decrypt_started
            if not np.isfinite(decoded).all():
                raise ValueError("SCU3 decoded aggregate is non-finite")
        except Exception as exc:
            record_failure(exc)
            raise
        # Used only for numerical-error diagnostics, never as the model update.
        reference = sum((v.detach().cpu().double() * float(w) for v,w in zip(vectors,weights)),
                        torch.zeros(codec.output_length, dtype=torch.float64))
        actual = torch.from_numpy(decoded).double()
        # Preserve the exact original model update. The new record only observes
        # raw float64 output, the consumed cast, and public inverse mapping.
        consumed = actual.to(dtype=vectors[0].dtype)
        numerical_observation = observe_aggregate(actual, consumed, reference, codec)
        error = actual - reference
        ref_norm, actual_norm, err_norm = [float(torch.linalg.vector_norm(v)) for v in (reference,actual,error)]
        denom = max(ref_norm, 1e-30)
        cosine = float(torch.dot(actual,reference)) / (ref_norm*actual_norm) if ref_norm and actual_norm else float(ref_norm==actual_norm)
        parallel = float(torch.dot(error,reference))/denom
        orthogonal = math.sqrt(max(0., err_norm**2-parallel**2))
        upload_bytes = sum(int(m["upload_bytes"]) for m in client_metrics)
        cipher_bytes = sum(int(m["ckks_ciphertext_bytes"]) for m in client_metrics)
        if upload_bytes != int(server_metric["upload_bytes_total"]):
            raise RuntimeError("Client/server serialized upload totals disagree")
        handshake = self.handshake_stats.handshake_wire_bytes_total if self.setup_pending else 0
        context_bytes = self.context_distribution_bytes if self.setup_pending else 0
        charged_setup_receipts = self.setup_receipts if self.setup_pending else []
        message_receipts = [*charged_setup_receipts, *upload_receipts, aggregate_receipt]
        record = {"protocol": "SCU3", "round": round_index, "layout": asdict(adapter.layout),
                  "codec_support_sha256": codec.support_sha256,
                  "actual_public_context_sha256": self.public_context_sha256,
                  "client_metrics": client_metrics, "server_metrics": server_metric,
                  "handshake_bytes_charged": handshake, "context_distribution_bytes_charged": context_bytes,
                  "setup_wall_time_s_charged": self.setup_wall_time_s if self.setup_pending else 0.,
                  "message_receipts": message_receipts,
                  "numerical_observation": numerical_observation,
                  "scope": "in_process_application_serialization; no network or authenticated_model_downlink_claim",
                  "known_adapter_security_gaps_resolved": False}
        _append_jsonl(self.cost_ledger_path, {
            "schema": "securefl_cost_event_v1", "event": "secure_round",
            "created_utc": _utc_now(), "run_identity_sha256": self.run_identity_sha256,
            "attempt_id": self.attempt_id,
            "round": int(round_index), "outcome": "committed",
            "message_receipts": [*upload_receipts, aggregate_receipt],
            "timing": {
                "ckks_encrypt_s": sum(m['ckks_encrypt_ms'] for m in client_metrics) / 1000,
                "aead_encrypt_s": sum(m['aead_encrypt_ms'] for m in client_metrics) / 1000,
                "aead_decrypt_s": server_metric['aead_decrypt_ms'] / 1000,
                "ckks_aggregate_s": server_metric['ckks_aggregate_ms'] / 1000,
                "ckks_decrypt_s": decrypt_s,
                "timer": "perf_counter/perf_counter_ns", "gpu_synchronized": False,
            },
            "scope": "single_process_application_serialization; not network traffic",
        })
        self.setup_pending = False
        self.last_round = round_index
        self.codec = None  # Every call must install this round's fresh mapping.
        mib = 1024**2
        return {"aggregated": consumed, "mean_comm_MB": upload_bytes/len(ids)/mib,
                "total_comm_MB": upload_bytes/mib, "server_to_decryptor_MB": len(aggregate_wire)/mib,
                "mean_upload_ratio": 1., "ckks_relative_error": err_norm/denom,
                "ckks_absolute_error_l2": err_norm, "plaintext_aggregate_l2": ref_norm,
                "decrypted_aggregate_l2": actual_norm, "ckks_update_cosine": cosine,
                "ckks_update_norm_ratio": actual_norm/denom,
                "ckks_parallel_error_ratio": parallel/denom, "ckks_orthogonal_error_ratio": orthogonal/denom,
                "encrypt_time_s": sum(m['ckks_encrypt_ms'] for m in client_metrics)/1000,
                "aggregate_time_s": server_metric['ckks_aggregate_ms']/1000, "decrypt_time_s": decrypt_s,
                "used_real_tenseal": True, "server_has_secret_key": False,
                "pqc_authenticated": True, "pqc_verified_uploads": len(ids), "pqc_rejected_uploads": 0,
                "pqc_round_auth_time_s": (sum(m['aead_encrypt_ms'] for m in client_metrics)+server_metric['aead_decrypt_ms'])/1000,
                "pqc_round_auth_overhead_bytes": upload_bytes-cipher_bytes,
                "ckks_signed_update_gain": 1., "transport_record": record}
