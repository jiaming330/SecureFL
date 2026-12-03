"""Opt-in, process-scoped deterministic execution. No algorithm/model changes.

The launcher must set REQUIRED_ENV before Python starts. Settings are part of
checkpoint identity; this is neither an OS attestation nor a cross-version
reproducibility guarantee. A fresh process is required to return to legacy mode.
"""
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import torch

POLICY = {'name': 'strict_repro_v1'}
REQUIRED_ENV = {'PYTHONHASHSEED': '42', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'NVIDIA_TF32_OVERRIDE': '0', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE': '0'}
_active = None
_strict_started = False


def _validate(policy, device):
    if type(policy) is not dict or policy != POLICY:
        raise ValueError('execution_policy must be exactly strict_repro_v1')
    if device not in ('cpu', 'cuda', 'cuda:0'):
        raise ValueError('strict_repro_v1 requires explicit cpu or cuda:0 device')
    bad = {k: os.environ.get(k) for k,v in REQUIRED_ENV.items() if os.environ.get(k) != v}
    if bad:
        raise RuntimeError('Set required environment before launching Python: ' + json.dumps(bad))


def snapshot(device):
    cuda = device.startswith('cuda')
    if cuda and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError('strict_repro_v1 CUDA qualification requires exactly one visible GPU')
    versions = {}
    for name in ('numpy', 'torchvision'):
        versions[name] = importlib.metadata.version(name)
    gpu = None
    if cuda:
        prop = torch.cuda.get_device_properties(0)
        gpu = {'name': prop.name, 'capability': [prop.major, prop.minor], 'total_memory': prop.total_memory}
    return {'policy': POLICY.copy(), 'device': 'cuda:0' if cuda else 'cpu',
            'python': platform.python_version(), 'platform': platform.platform(),
            'machine': platform.machine(), 'processor': platform.processor(),
            'packages': versions, 'torch': str(torch.__version__),
            'torch_build_sha256': hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
            'cuda_build': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'gpu': gpu,
            'environment': {k: os.environ.get(k) for k in REQUIRED_ENV},
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'num_threads': torch.get_num_threads(), 'num_interop_threads': torch.get_num_interop_threads()}


def apply_policy(policy, device):
    global _active, _strict_started
    if policy is None:
        if _active is not None or _strict_started:
            raise RuntimeError('Legacy run after strict policy requires a fresh process')
        return None
    _validate(policy, device)
    if _active is None:
        if _strict_started:
            raise RuntimeError('Earlier strict initialization failed; use a fresh process')
        if torch.cuda.is_initialized():
            raise RuntimeError('Apply execution_policy before CUDA initialization in a fresh process')
        _strict_started = True
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        observed = snapshot(device)
        expected = {'deterministic_algorithms': True, 'warn_only': False, 'cudnn_benchmark': False,
                    'cudnn_deterministic': True, 'cudnn_allow_tf32': False, 'matmul_allow_tf32': False,
                    'float32_matmul_precision': 'highest', 'num_threads': 1, 'num_interop_threads': 1}
        if any(observed[k] != v for k,v in expected.items()):
            raise RuntimeError('Strict execution settings did not take effect')
        _active = observed
    elif snapshot(device) != _active:
        raise RuntimeError('Execution environment/settings changed within the process')
    # Return a defensive copy; caller must not alter the process policy record.
    return json.loads(json.dumps(_active))


def bind_identity(identity, profile):
    if profile is None:
        return identity
    return {'execution_identity_version': 1, 'caller_identity': identity, 'runtime': profile}


def record_startup(directory, profile, resume):
    if profile is None or directory is None:
        return
    folder = Path(directory) / 'execution_policy_observations'
    folder.mkdir(parents=True, exist_ok=True)
    # PID belongs only in the observation, not the stable identity. Exclusive
    # creation preserves each start/resume observation without overwriting it.
    n = 0
    while (folder / f'{os.getpid()}_{n}.json').exists():
        n += 1
    with (folder / f'{os.getpid()}_{n}.json').open('x', encoding='utf-8') as f:
        json.dump({'profile': profile, 'pid': os.getpid(), 'resume_requested': bool(resume),
                   'scope': 'effective settings; not permission or C3 evidence'}, f, indent=2, allow_nan=False)
