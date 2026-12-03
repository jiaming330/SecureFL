"""Check an explicitly named test file under the coordinator OS account without reading its contents."""
import argparse
import json
from pathlib import Path


def check(path):
    try:
        with path.open("rb"):
            return "readable"
    except PermissionError:
        return "permission_denied"
    except FileNotFoundError:
        return "path_missing_or_unmounted"
    except OSError:
        return "unverified_os_error"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path,help="Known team-owned test file or marker, agreed with the site")
    result=check(p.parse_args().file)
    print(json.dumps(dict(access=result),indent=2))
    raise SystemExit(0 if result=="permission_denied" else 2)

