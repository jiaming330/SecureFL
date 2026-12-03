"""Offline station enrollment: only a signed request leaves the station."""
import json
import hashlib
from pathlib import Path
import re
import shutil

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from site_vault import private_dir


def common_name(role):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, role)])


def enroll(role, directory):
    if not re.fullmatch(r"site-[1-8]",role):
        raise ValueError("Expected site-1 through site-8")
    private_dir(directory)
    key = ec.generate_private_key(ec.SECP256R1())
    with (directory/"key.pem").open("xb") as f:
        (directory/"key.pem").chmod(0o600)
        f.write(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    from pq_station import generate,extension
    csr = x509.CertificateSigningRequestBuilder().subject_name(common_name(role)).add_extension(
        extension(generate(directory)),critical=False).sign(key,hashes.SHA256())
    (directory/(role+".csr")).write_bytes(csr.public_bytes(serialization.Encoding.PEM))
    print("CSR file SHA-256",hashlib.sha256((directory/(role+".csr")).read_bytes()).hexdigest())


def requested_keys(directory, sites):
    if {p.stem for p in directory.glob("*.csr")} != set(sites):
        raise ValueError("CSR roster differs from job roster")
    keys = {}
    for role in sites:
        csr=x509.load_pem_x509_csr((directory/(role+".csr")).read_bytes())
        key=csr.public_key()
        if (not csr.is_signature_valid or csr.subject!=common_name(role)
                or not isinstance(key,ec.EllipticCurvePublicKey) or not isinstance(key.curve,ec.SECP256R1)):
            raise ValueError("Invalid site CSR: "+role)
        keys[role]=key
    if len({k.public_numbers() for k in keys.values()})!=len(keys):
        raise ValueError("Each site requires its own key")
    return keys


def activate(identity,issued,out,ca_sha256):
    kit=json.loads((issued/"kit.json").read_bytes())
    role=kit["role"]
    ca=x509.load_pem_x509_certificate((issued/"ca.pem").read_bytes())
    if ca.fingerprint(hashes.SHA256()).hex()!=ca_sha256.lower():
        raise ValueError("CA fingerprint mismatch")
    leaf=x509.load_pem_x509_certificate((issued/"cert.pem").read_bytes())
    leaf.verify_directly_issued_by(ca)
    private=serialization.load_pem_private_key((identity/"key.pem").read_bytes(),password=None)
    if (role not in kit["job"]["sites"] or leaf.subject!=common_name(role)
            or kit["job"]["certificates"][role]!=leaf.fingerprint(hashes.SHA256()).hex()
            or private.public_key().public_numbers()!=leaf.public_key().public_numbers()):
        raise ValueError("Issued certificate does not match site identity")
    private_dir(out)
    for name in ("kit.json","ca.pem","cert.pem"):
        shutil.copyfile(issued/name,out/name)
    shutil.copy2(identity/"key.pem",out/"key.pem")
    if kit["job"].get("application_profile"):
        shutil.copy2(identity/"mldsa.private",out/"mldsa.private")

