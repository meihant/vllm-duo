"""Verify the archived experiment files and optionally rebuild the two experiment reports offline."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
manifest = root / "snapshot" / "SHA256SUMS"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify():
    files = manifest.read_text(encoding="utf8").splitlines()
    failures = []
    for line in files:
        expected, name = line.split("  ", 1)
        path = root / name
        if not path.is_file() or digest(path) != expected:
            failures.append(name)
    if failures:
        raise SystemExit("Missing or modified files\n" + "\n".join(failures))
    print("Verified %d SHA-256 digests" % len(files), flush=True)

def reports():
    for name, targets in (
        ("kv_preemption_results", ("report.md", "runs.csv")),
        ("phase2_results", ("report.md", "runs.csv", "windows.csv", "windows_raw.csv", "transitions.csv")),
    ):
        original = root / "artifacts" / name
        with tempfile.TemporaryDirectory() as scratch:
            copy = Path(scratch) / name
            shutil.copytree(original, copy)
            for target in targets:
                (copy / target).unlink()
            subprocess.run([sys.executable, "code/report.py"], check=True, cwd=str(copy))
            for target in targets:
                if digest(original / target) != digest(copy / target):
                    raise SystemExit("Rebuilt file differs: " + name + "/" + target)
            print(name + " reproduced successfully", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", action="store_true", help="rebuild reports in temporary copies")
    args = parser.parse_args()
    verify()
    if args.reports:
        reports()
