"""Recreate the course ZIP from a clean Git checkout using only the standard library."""
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package import NAME, P, ROOT, build_zip, digest, files


def main():
    if not __debug__:
        raise SystemExit("Run Python with assertions enabled.")
    os.chdir(ROOT)
    proof = json.loads((P / "release.json").read_text())
    target = P / NAME
    if target.exists():
        if digest(target.read_bytes()) != proof["sha256"]:
            raise SystemExit(f"Existing {target} differs from the release. It was left untouched.")
    else:
        with tempfile.TemporaryDirectory(dir=P) as folder:
            payload = files()
            tmp = Path(folder) / NAME
            build_zip(tmp, payload)
            if (len(payload) != proof["files"] or tmp.stat().st_size != proof["bytes"]
                    or digest(tmp.read_bytes()) != proof["sha256"]):
                raise SystemExit("ZIP differs from the release. Use a clean checkout and the documented Python version.")
            os.link(tmp, target)
    print(f'{proof["sha256"]}  {target.relative_to(ROOT)}')


if __name__ == "__main__":
    main()
