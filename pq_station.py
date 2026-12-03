"""Job-scoped post-quantum identities, authenticated KEM and directional record protection."""
import base64
import hashlib
import json
import sys
from pathlib import Path
import struct
from time import perf_counter

from cryptography import x509
from pqcrypto.sign import ml_dsa_65 as dsa
sys.path.insert(0,str(Path(__file__).resolve().parent/"core"))
from crypto.pqc_identity_channel import (
    SignatureIdentity, ServerOffer, ClientResponse, PQCClient, PQCServer, hkdf_sha256,
)
from crypto.secure_channel import SecureEnvelope, seal_session, open_session

PROFILE = "SecureFL-Sites-PQ/1"
OID = x509.ObjectIdentifier("2.25.286435112546005637257538943145385700421")

def public(record):
    value=record.extensions.get_extension_for_oid(OID).value.value
    if len(value)!=dsa.PUBLIC_KEY_SIZE: raise ValueError("Invalid station ML-DSA public key")
    return value

def extension(key):
    return x509.UnrecognizedExtension(OID,key)

def generate(folder):
    pk,sk=dsa.keygen()
    path=folder/"mldsa.private"
    with path.open("xb") as f:
        path.chmod(0o600)
        f.write(sk)
    return pk

def signed(folder,purpose,body):
    return base64.b64encode(dsa.sign((folder/"mldsa.private").read_bytes(),PROFILE.encode()+purpose+body)).decode("ascii")

def verify(key,purpose,body,signature):
    result=dsa.verify(key,PROFILE.encode()+purpose+body,base64.b64decode(signature,validate=True))
    if result is False: raise ValueError("Invalid station ML-DSA signature")

def parse(body,cls):
    obj=json.loads(body)
    if cls is ServerOffer:
        item=cls(obj["session_id"],obj["server_id"],obj["nonce"],decode(obj["kem_public_key_b64"]),
                 decode(obj["signature_b64"]),obj["created_ns"])
    else:
        item=cls(obj["session_id"],obj["client_id"],obj["server_offer_sha256"],decode(obj["kem_ciphertext_b64"]),decode(obj["signature_b64"]))
    if item.to_wire_bytes()!=body: raise ValueError("Noncanonical PQ handshake")
    return item

def decode(value):
    return base64.b64decode(value,validate=True)

class Records:
    def __init__(self,session,binding,server,counters):
        self.sid=session.session_id.encode()
        self.tx=b"S" if server else b"C"
        self.rx=b"C" if server else b"S"
        self.keys={direction:hkdf_sha256(session.session_key,salt=hashlib.sha256(self.sid).digest(),
                       info=PROFILE.encode()+binding.encode()+direction) for direction in (self.tx,self.rx)}
        self.sent=self.received=0
        self.counters=counters

    def aad(self,direction,seq,meta):
        return self.sid+direction+struct.pack("!Q",seq)+meta

    def seal(self,meta,body):
        env,_=seal_session(self.keys[self.tx],body,self.aad(self.tx,self.sent,meta),
                           nonce=self.sent.to_bytes(12,"big"))
        out=env.serialize()
        self.sent+=1
        self.counters["pq_sealed_records"]+=1
        self.counters["pq_record_overhead_tx"]+=len(out)-len(body)
        return out

    def open(self,meta,body):
        env=SecureEnvelope.deserialize(body)
        if env.nonce!=self.received.to_bytes(12,"big"):raise ValueError("Unexpected PQ record sequence")
        plain,_=open_session(self.keys[self.rx],env,self.aad(self.rx,self.received,meta))
        self.received+=1
        self.counters["pq_verified_records"]+=1
        return plain

def establish(channel,folder,server):
    from site_transport import exact
    sock=channel.sock
    binding=channel.job+"/"+channel.site
    who=binding+("/coordinator" if server else "/site")
    other=binding+("/site" if server else "/coordinator")
    own=x509.load_pem_x509_certificate((folder/"cert.pem").read_bytes())
    peer=x509.load_der_x509_certificate(sock.getpeercert(binary_form=True))
    ident=SignatureIdentity(who,public(own),(folder/"mldsa.private").read_bytes())
    started=perf_counter()
    def send(record):
        body=record.to_wire_bytes()
        sock.sendall(struct.pack("!I",len(body))+body)
        sock.counters["pq_handshake_tx"]+=4+len(body)
    def receive(cls):
        length=struct.unpack("!I",exact(sock,4))[0]
        if not 1<=length<=16384:raise ValueError("Invalid PQ handshake length")
        rec=parse(exact(sock,length),cls)
        sock.counters["pq_handshake_rx"]+=4+length
        return rec
    if server:
        actor=PQCServer(ident)
        actor.register_client_identity(other,public(peer))
        offer=actor.create_offer()
        send(offer)
        response=receive(ClientResponse)
        if response.client_id!=other:raise ValueError("Wrong PQ client for this job")
        session=actor.accept_response(response,client_signature_public_key=public(peer))
    else:
        offer=receive(ServerOffer)
        if offer.server_id!=other:raise ValueError("Wrong PQ server for this job")
        response,session=PQCClient(ident,public(peer)).respond_to_offer(offer)
        send(response)
    sock.counters["pq_handshake_elapsed_s"]=perf_counter()-started
    return Records(session,binding,server,sock.counters)

