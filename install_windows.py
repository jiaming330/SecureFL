"""Create a fresh CPU environment and preserve original download/install output."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import struct

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-dir', type=Path, default=ROOT/'.venv')
    parser.add_argument('--wheel-dir', type=Path, default=ROOT/'wheelhouse')
    parser.add_argument('--log-dir', type=Path, default=ROOT/'install_logs')
    args = parser.parse_args()
    if sys.platform != 'win32' or sys.version_info[:2] != (3, 12) or struct.calcsize('P') != 8:
        raise SystemExit('This installer is qualified for Windows x64 / Python 3.12 only.')
    args.env_dir = args.env_dir.resolve()
    if args.env_dir.exists():
        raise SystemExit('Environment directory already exists. Use another new directory or reuse it via SECUREFL_PYTHON.')
    if shutil.disk_usage(ROOT).free < 4*1024**3:
        raise SystemExit('At least 4 GiB free disk space is required for installation staging.')
    args.log_dir.mkdir(parents=True, exist_ok=False)
    args.wheel_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    def run(stage, command):
        started = time.monotonic()
        row = dict(stage=stage, command=command, start_utc=datetime.now(timezone.utc).isoformat())
        rows.append(row)
        print('Running '+stage, flush=True)
        try:
            with (args.log_dir/(stage+'.log')).open('xb') as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            row['exitcode'] = result.returncode
            result.check_returncode()
        finally:
            row.update(wall_seconds=time.monotonic()-started, finish_utc=datetime.now(timezone.utc).isoformat())
            (args.log_dir/'INSTALL.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    run('create_environment', [sys.executable, '-m', 'venv', str(args.env_dir)])
    python = str(args.env_dir/'Scripts/python.exe')
    run('download', [python, '-m', 'pip', 'download', '--no-cache-dir', '--retries', '1', '--timeout', '30',
                     '--dest', str(args.wheel_dir), '--index-url', 'https://pypi.org/simple',
                     '--extra-index-url', 'https://download.pytorch.org/whl/cpu',
                     '-r', str(ROOT/'requirements-windows-cpu.txt')])
    run('install', [python, '-m', 'pip', 'install', '--no-index', '--find-links', str(args.wheel_dir),
                    '-r', str(ROOT/'requirements-windows-cpu.txt')])
    run('pip_check', [python, '-m', 'pip', 'check'])
    run('freeze', [python, '-m', 'pip', 'freeze'])
    print('Installed. Set SECUREFL_PYTHON='+python, flush=True)


if __name__ == '__main__':
    main()
