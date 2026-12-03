"""Per-job certificates and ordered, bounded frames for authenticated role processes."""
import datetime
import hashlib
import json
import ssl
import struct
from time import perf_counter
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

LIMIT = 48*1024*1024
SERVER = "coordinator.securefl"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def issue_kits(root, job, requests=None):
    from site_enrollment import requested_keys
    supplied = requested_keys(requests,job["sites"]) if requests else {}
    now = datetime.datetime.now(datetime.timezone.utc)
    def name(s):
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,s)])
    def cert(who, key, issuer):
        return (x509.CertificateBuilder().subject_name(name(who)).issuer_name(name(issuer))
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now-datetime.timedelta(minutes=5)).not_valid_after(now+datetime.timedelta(days=30)))
    ca = ec.generate_private_key(ec.SECP256R1())
    issuer = "SecureFL " + job["id"]
    ca_builder=cert(issuer,ca,issuer).add_extension(x509.BasicConstraints(ca=True,path_length=0),True)
    hybrid=bool(job.get("application_profile"))
    if hybrid:
        from pq_station import PROFILE,generate,extension,public
        if job["application_profile"]!=PROFILE or not requests:raise ValueError("PQ mode requires independently enrolled sites")
        (root/"coordinator").mkdir(mode=0o700)
        pq_server=generate(root/"coordinator")
        ca_builder=ca_builder.add_extension(extension(pq_server),False)
    root_cert=ca_builder.sign(ca,hashes.SHA256())
    pins = {}
    for role in ["coordinator", *job["sites"]]:
        dst = root/role
        dst.mkdir(mode=0o700,exist_ok=hybrid and role=="coordinator")
        key = None if role in supplied else ec.generate_private_key(ec.SECP256R1())
        ec_public = supplied[role] if key is None else key.public_key()
        builder = (x509.CertificateBuilder().subject_name(name(role)).issuer_name(name(issuer))
                   .public_key(ec_public).serial_number(x509.random_serial_number())
                   .not_valid_before(now-datetime.timedelta(minutes=5)).not_valid_after(now+datetime.timedelta(days=30))
                   .add_extension(x509.BasicConstraints(ca=False,path_length=None),True))
        server = role == "coordinator"
        if hybrid:
            pq=pq_server if server else public(x509.load_pem_x509_csr((requests/(role+".csr")).read_bytes()))
            builder=builder.add_extension(extension(pq),False)
        builder = builder.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH if server else ExtendedKeyUsageOID.CLIENT_AUTH]),True)
        if server:
            builder = builder.add_extension(x509.SubjectAlternativeName([x509.DNSName(SERVER)]),False)
        leaf = builder.sign(ca,hashes.SHA256())
        pins[role] = digest(leaf.public_bytes(serialization.Encoding.DER))
        (dst/"ca.pem").write_bytes(root_cert.public_bytes(serialization.Encoding.PEM))
        (dst/"cert.pem").write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
        if key is not None:
            with (dst/"key.pem").open("xb") as f:
                (dst/"key.pem").chmod(0o600)
                f.write(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
    job["certificates"] = pins
    for role in pins:
        (root/role/"kit.json").write_text(json.dumps(dict(role=role,job=job),indent=2),"utf8")
    print("CA SHA-256",root_cert.fingerprint(hashes.SHA256()).hex(),flush=True)


def tls(folder, server):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(str(folder/"ca.pem"))
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(str(folder/"cert.pem"),str(folder/"key.pem"))
    return ctx


def exact(sock, size):
    buf = bytearray()
    while len(buf)<size:
        part = sock.recv(min(65536,size-len(buf)))
        if not part:
            raise EOFError("Peer disconnected before frame completion")
        buf.extend(part)
    return bytes(buf)


class Channel:
    def __init__(self,sock,job,observer,site,folder=None,server=False):
        self.sock = sock
        self.observer,self.site=observer,site
        self.job = digest(json.dumps(job,sort_keys=True,separators=(",",":")).encode())
        self.protection=None
        if job.get("application_profile"):
            from pq_station import establish,PROFILE
            if job["application_profile"]!=PROFILE:raise ValueError("Unsupported application protocol")
            self.protection=establish(self,folder,server)

    def send(self, kind, rnd, body=b"", **fields):
        meta=json.dumps(dict(job=self.job,kind=kind,round=rnd,**fields),allow_nan=False).encode()
        if len(meta)>4096 or len(body)>LIMIT:
            raise ValueError("Frame too large")
        started=perf_counter()
        if self.protection:
            body=self.protection.seal(meta,body)
        try:
            self.sock.sendall(struct.pack("!II",len(meta),len(body))+meta)
            self.sock.sendall(body)
        except (OSError,EOFError) as exc:
            self.observer.failed(self.site,exc,rnd)
            raise
        self.observer.frame(self.site,"tx",kind,rnd,len(body),8+len(meta)+len(body),perf_counter()-started)

    def receive(self,kind,rnd):
        try:
            return self._receive(kind,rnd)
        except (OSError,EOFError,ValueError) as exc:
            self.observer.failed(self.site,exc,rnd)
            raise

    def _receive(self,kind,rnd):
        started=perf_counter()
        n,m=struct.unpack("!II",exact(self.sock,8))
        if not 0<n<=4096 or m>LIMIT+(64 if self.protection else 0):
            raise ValueError("Invalid frame length")
        rawmeta=exact(self.sock,n)
        meta=json.loads(rawmeta)
        if (meta["job"],meta["kind"],meta["round"])!=(self.job,kind,rnd):
            raise ValueError("Unexpected job, operation or round")
        body=exact(self.sock,m)
        if self.protection:
            body=self.protection.open(rawmeta,body)
            if len(body)>LIMIT:raise ValueError("Invalid plaintext length")
        self.observer.frame(self.site,"rx",kind,rnd,m,8+n+m,perf_counter()-started)
        return meta,body

