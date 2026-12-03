"""Exercise usable, missing-PQC and changed-input diagnostic paths in isolated copies."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    def check(label, cwd, extra_path=None):
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        if extra_path:
            env['PYTHONPATH'] = str(extra_path)
        result = subprocess.run([sys.executable, '-B', str(cwd/'preflight.py')], cwd=cwd,
                                env=env, capture_output=True, timeout=240)
        (args.output/(label+'.stdout.log')).write_bytes(result.stdout)
        (args.output/(label+'.stderr.log')).write_bytes(result.stderr)
        report = json.loads(result.stdout)
        (args.output/(label+'.json')).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        return report
    normal = check('usable', root)
    assert normal['available'] == {'ckks': True, 'pqc': True}
    blocker = args.output/'fixture_import_blocker'
    blocker.mkdir()
    (blocker/'sitecustomize.py').write_text(
        "import sys\nclass BlockPQC:\n def find_spec(self, fullname, path=None, target=None):\n"
        "  if fullname == 'pqcrypto' or fullname.startswith('pqcrypto.'):\n"
        "   raise ModuleNotFoundError('controlled fixture: pqcrypto unavailable')\n"
        "sys.meta_path.insert(0, BlockPQC())\n", encoding='utf-8')
    missing = check('missing_pqc_fixture', root, blocker)
    assert missing['available'] == {'ckks': True, 'pqc': False}
    copy = args.output/'中文 带空格 样本副本'
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns('evidence', 'runs', '__pycache__', '.venv', 'wheelhouse', 'install_logs'))
    good_path = check('chinese_space_path', copy)
    assert all(good_path['available'].values())
    sample = copy/'samples.npz'
    data = sample.read_bytes()
    sample.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    changed = check('changed_sample_fixture', copy)
    assert changed['available'] == {'ckks': False, 'pqc': False}
    summary = dict(passed=True, checks=['usable environment', 'controlled missing PQC',
                                       'real Chinese/spaced path copy', 'changed sample copy'],
                   original_samples_unchanged=(root/'samples.npz').read_bytes() == data,
                   scope='backend diagnostic contracts; UI screenshots not captured')
    (args.output/'SUMMARY.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
