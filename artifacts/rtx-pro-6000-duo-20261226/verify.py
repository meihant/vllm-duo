"""Verify the archived benchmark with the Python standard library only."""
import csv
import hashlib
import json
import lzma
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, name):
    if not ok:
        raise ValueError("Verification failed for " + str(name))


def check_output(raw, row, ids):
    samples = [json.loads(line) for line in raw.splitlines()]
    count = int(row["requests"])
    check(len(samples) == count, row["path"])
    check([s["id"] for s in samples] == ids[row["split"]][:count], "question order")
    check(sum(len(s["tokens"]) for s in samples) == int(row["tokens"]), "token count")
    for key in ("tokens", "actions", "cursor"):
        expected = row[key + "_hash"]
        if expected:
            data = [s[key] for s in samples]
            check(sha(json.dumps(data, separators=(",", ":")).encode()) == expected,
                  (row["path"], key))
    if row["accuracy"]:
        check(sum(s["correct"] for s in samples) / count == float(row["accuracy"]),
              (row["path"], "accuracy"))


def main():
    for name in ("manifest.json", "frozen.json", "p1_frozen.json", "cost.json", "runs.tar.xz"):
        expected = (ROOT / (name + ".sha256")).read_text().split()[0]
        check(sha((ROOT / name).read_bytes()) == expected, name)
    manifest = read("manifest.json")
    check(read("frozen.json")["manifest"] == manifest["code_hash"], "baseline")
    for name, expected in manifest["files"].items():
        if name.startswith("exp/") and not name.endswith((".so", "/_version.py")):
            file = ROOT.parents[1] / name[4:]
        elif name.startswith("splits/") or name == "weights.sha256":
            file = ROOT / name
        elif name == "changes/duo.patch":
            file = ROOT / "duo.patch"
        elif "/" not in name:
            file = ROOT / "driver" / name
        else:
            continue
        check(sha(file.read_bytes()) == expected, file)
    with (ROOT / "runs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {s: read("splits/" + s + ".ids") for s in ("dev", "formal")}
    check(not set(ids["dev"]).intersection(ids["formal"]), "split overlap")
    expected_outputs = {r["path"] + "/" + r["mode"] + ".jsonl": r for r in rows}
    folders = {r["path"] for r in rows}
    check(len(rows) == len(expected_outputs) == 216, "measurement count")
    check(len(folders) == read("progress.json")["completed"] == 167, "run count")
    results, done, hashes, outputs = {}, {}, {}, {}
    with lzma.open(ROOT / "runs.tar.xz") as f, tarfile.open(fileobj=f, mode="r|") as tar:
        for member in tar:
            raw = tar.extractfile(member).read()
            name = member.name
            folder, _, filename = name.rpartition("/")
            check(name not in hashes, name)
            hashes[name] = sha(raw)
            if name == "outputs.json":
                outputs = json.loads(raw)
            elif filename == "DONE":
                done[folder] = json.loads(raw)["files"]
            elif filename == "result.json":
                results[folder] = json.loads(raw)
            elif name in expected_outputs:
                check_output(raw, expected_outputs[name], ids)
    check(set(done) == set(results) == folders, "run folders")
    check(set(outputs) == {name + ".gz" for name in expected_outputs}, "output index")
    for folder, files in done.items():
        for filename, expected in files.items():
            name = folder + "/" + filename
            if name in outputs:
                expected = outputs[name]["sha256"]
                name = name[:-3]
            check(hashes[name] == expected, name)
    for row in rows:
        result = results[row["path"]][row["mode"]]
        for key, value in result.items():
            check(row[key] == ("" if value is None else str(value)), (row["path"], key))
    print("Verified 167 runs, 216 measurements, per-question outputs and runtime sources.")


if __name__ == "__main__":
    main()
