"""Fail closed before reusing system-matrix output from another source/config.

This guards config/source/runtime and produced artifacts. Dataset-content and
split hashes still require the research runner or the next formal-runner work.
"""
from pathlib import Path
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def source_hash(root):
    root = Path(root)
    ignored = {'results', 'datasets', '.test_runs', '.test_tmp', '__pycache__', '.git'}
    return digest({p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob('*.py'))
                   if not any(part in ignored for part in p.relative_to(root).parts)})


def identity(config, spec, code_hash, environment):
    # Exclude output location only. Preserve data location and all effective knobs.
    effective = {key: value for key, value in config.items() if key != 'logging'}
    runtime = {key: environment[key] for key in
               ['python', 'platform', 'packages', 'cuda_available', 'cuda_version', 'cuda_devices']}
    return {'schema': 1, 'config': effective, 'spec': spec,
            'source_sha256': code_hash, 'runtime': runtime,
            'data_identity_scope': 'configured path and sample caps; content/split hashes not yet included'}


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def claim_run(directory, run_identity):
    directory = Path(directory)
    marker = directory / 'run_identity.json'
    if marker.exists():
        if json.loads(marker.read_text(encoding='utf-8')) != run_identity:
            raise ValueError('Existing run config/source/runtime differs; use a fresh output directory')
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError('Unidentified historical output; use a fresh output directory')
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(marker, run_identity)


def seal_completion(directory, run_identity, rounds):
    directory = Path(directory)
    paths = [directory / 'config_snapshot.yaml', directory / 'run_identity.json']
    for pattern in ['*_round_logs.csv', '*_checkpoint.pt', '*_summary.json']:
        matches = list(directory.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one {pattern} artifact')
        paths.extend(matches)
    receipt = {'identity_sha256': digest(run_identity), 'rounds': int(rounds),
               'artifacts': {p.name: sha256(p) for p in paths}}
    atomic_json(directory / 'completion_receipt.json', receipt)


def verify_completion(directory, run_identity, rounds):
    directory = Path(directory)
    receipt = json.loads((directory / 'completion_receipt.json').read_text(encoding='utf-8'))
    if receipt['identity_sha256'] != digest(run_identity) or receipt['rounds'] != int(rounds):
        raise ValueError('Completion identity/round budget mismatch')
    required = {'config_snapshot.yaml', 'run_identity.json'}
    for pattern in ['*_round_logs.csv', '*_checkpoint.pt', '*_summary.json']:
        matches = list(directory.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one {pattern} artifact')
        required.add(matches[0].name)
    if set(receipt['artifacts']) != required:
        raise ValueError('Completion receipt must cover every required artifact')
    for name, expected in receipt['artifacts'].items():
        if Path(name).name != name or not (directory / name).is_file() or sha256(directory / name) != expected:
            raise ValueError(f'Completion artifact mismatch: {name}')
