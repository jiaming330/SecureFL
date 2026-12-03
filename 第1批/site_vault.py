"""Station-local authenticated data storage. Windows keys are protected with user DPAPI."""
import ctypes
from ctypes import wintypes
import io
import json
import os
from pathlib import Path
import secrets
import subprocess
import hashlib
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

AAD=b"SecureFL-site-data-v1"


def account_id():
    if os.name!="nt":
        return str(os.getuid())
    import csv
    line=subprocess.check_output(["whoami","/user","/fo","csv","/nh"],encoding="utf8",errors="replace")
    sid=next(csv.reader([line.strip()]))[-1]
    if not sid.startswith("S-1-"):
        raise RuntimeError("Cannot identify Windows account")
    return sid


def principal_tag(job_id):
    if os.name=="nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"SOFTWARE\Microsoft\Cryptography") as key:
            machine=winreg.QueryValueEx(key,"MachineGuid")[0]
    else:
        machine=Path("/etc/machine-id").read_text().strip()
    return hashlib.sha256(f"{job_id}|{machine}|{account_id()}".encode()).hexdigest()


def dpapi(data, protect):
    # Windows allocates the returned buffer; release it using LocalFree.
    class Blob(ctypes.Structure):
        _fields_=[("n",wintypes.DWORD),("p",ctypes.POINTER(ctypes.c_ubyte))]
    storage=(ctypes.c_ubyte*len(data)).from_buffer_copy(data)
    src=Blob(len(data),storage)
    dst=Blob()
    lib=ctypes.WinDLL("crypt32",use_last_error=True)
    fn=lib.CryptProtectData if protect else lib.CryptUnprotectData
    fn.argtypes=[ctypes.POINTER(Blob),ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
                 ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(Blob)]
    fn.restype=wintypes.BOOL
    if not fn(ctypes.byref(src),None,None,None,None,1,ctypes.byref(dst)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(dst.p,dst.n)
    finally:
        free=ctypes.windll.kernel32.LocalFree
        free.argtypes=[ctypes.c_void_p]
        free.restype=ctypes.c_void_p
        free(dst.p)


def private_dir(folder):
    folder=folder.resolve()
    if os.name=="nt" and ctypes.windll.kernel32.GetDriveTypeW(folder.anchor)!=3:
        raise ValueError("Use a local fixed drive for the private directory")
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    if os.name=="nt":
        sid=account_id()
        # Touch only the newly created empty directory, before writing secrets.
        subprocess.run(["icacls",str(folder),"/inheritance:r","/grant:r","*"+sid+":(OI)(CI)F"],
                       check=True,stdout=subprocess.DEVNULL)
    else:
        folder.chmod(0o700)


def seal(source,folder):
    private_dir(folder)
    key=secrets.token_bytes(32)
    nonce=secrets.token_bytes(12)
    cipher=AESGCM(key).encrypt(nonce,source.read_bytes(),AAD)
    (folder/"samples.enc").write_bytes(nonce+cipher)
    key_path=folder/"station.key"
    key_path.write_bytes(dpapi(key,True) if os.name=="nt" else key)
    key_path.chmod(0o600)
    (folder/"vault.json").write_text(json.dumps(dict(version=1,backend="dpapi-user" if os.name=="nt" else "posix-owner")),"utf8")


def open_data(folder):
    meta=json.loads((folder/"vault.json").read_bytes())
    backend="dpapi-user" if os.name=="nt" else "posix-owner"
    if meta!={"version":1,"backend":backend}:
        raise ValueError("Vault backend or version mismatch")
    path=folder/"station.key"
    if os.name!="nt" and (folder.stat().st_mode&0o077 or path.stat().st_mode&0o077 or path.stat().st_uid!=os.getuid()):
        raise PermissionError("Private vault requires the station account and owner-only permissions")
    key=path.read_bytes()
    if os.name=="nt":
        key=dpapi(key,False)
    raw=(folder/"samples.enc").read_bytes()
    return io.BytesIO(AESGCM(key).decrypt(raw[:12],raw[12:],AAD))

