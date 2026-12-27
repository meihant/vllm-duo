"""Offline integrity and consistency checks for the V100 pilot."""
import hashlib
import json
import math
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check_archive():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    sets = read("split.json")["sets"]
    items = [r for rows in sets.values() for r in rows]
    for key in ("id", "hash"):
        assert len({r[key] for r in items}) == len(items)
    rows = defaultdict(list)
    times = defaultdict(float)
    fixed = defaultdict(set)
    replay = []
    with tarfile.open(ROOT / "runs.tar.xz", "r:xz") as archive:
        seen = set()
        for file in archive:
            path = Path(file.name)
            assert file.isfile() and file.name not in seen
            seen.add(file.name)
            obj = json.load(archive.extractfile(file))
            kind = path.parts[0]
            if kind == "out":
                _, group, part, _ = path.parts
                assert obj["conf"][0] == group and obj["conf"][3] == part
                assert obj["preempt"] == 0
                rows[group, part].extend(obj["rows"])
                times[group, part] += obj["elapsed"]
            elif kind == "fixed":
                _, group, part, _ = path.parts
                assert path.stem == obj["id"]
                fixed[group, part].add(obj["id"])
            else:
                assert kind == "oracle" and obj["diffs"] == obj["flips"] == 0
                replay.extend(obj["flushes"])
        assert len(seen) == 261 + 192 + 16
    for (group, part), batch in rows.items():
        expected = sets[part][:8] if (group, part) == ("L", "dev") else sets[part]
        assert [x["id"] for x in batch] == [x["id"] for x in expected]
        for x in batch:
            assert x["P"] == len(x["prompt"])
            assert not x["ok"] or x["finish"] == "stop"
            assert group == "L" or len(x["ids"]) == len(x["acts"])
    for part, groups in read("paired.json").items():
        for group, stats in groups.items():
            batch = rows.get((group, part))
            if stats is None:
                assert not batch
                continue
            base = rows["D", part][:len(batch)]
            assert [x["prompt"] for x in batch] == [x["prompt"] for x in base]
            delta = [int(x["ok"]) - int(y["ok"]) for x, y in zip(batch, base)]
            assert (delta.count(-1), delta.count(1)) == (stats["lost"], stats["gain"])
            assert stats["n"] == len(batch)
            assert stats["correct"] == sum(x["ok"] for x in batch)
            assert stats["trunc"] == sum(x["finish"] == "length" for x in batch)
            assert stats["tokens"] == sum(len(x["ids"]) for x in batch)
            assert math.isclose(stats["sec"], times[group, part])
            assert math.isclose(stats["cps"], stats["correct"] / stats["sec"])
    gap = read("cal_gap.json")
    cal = rows["D", "cal"]
    assert sum(len(x["ids"]) for x in cal) == gap["tokens"] == 58737
    assert sum(sum(x["acts"]) for x in cal) == gap["calls"] == 20689
    assert sum(len(x["loc"]) for x in read("fit.json")["train"]) == 57685
    assert len(read("heads.json")["samples"]) == 1728
    for group, parts in (("A", ["dev"]), ("B", ["dev", "dev3500", "dev7500"])):
        for part in parts:
            assert fixed[group, part] == {r["id"] for r in sets[part]}
    oracle = read("oracle_summary.json")
    assert len(replay) == oracle["batches"]
    assert sum(x["skipped"] for x in replay) == oracle["skipped"]
    assert sum("base_ms" in x for x in replay) == oracle["pairs"]
    for key in ("base_ms", "ideal_ms"):
        assert math.isclose(sum(x.get(key, 0) for x in replay), oracle[key])


def check_gpu_records():
    dirs = list((ROOT / "timing").glob("*_*_*"))
    assert len(dirs) == 6
    for folder in dirs:
        for group in ("D", "B_4_1024", "L"):
            data = read(folder / (group + ".json"))
            assert [r["warm"] for r in data["raw"]] == [True] * 2 + [False] * 5
            assert statistics.median(r["sec"] for r in data["raw"][2:]) == data["q"][1]
            assert len(read(folder / (group + ".profile"))["samples"]) == int(folder.name.split("_")[1])
    for group, counts in (("D", (4, 2)), ("B_4_1024", (5, 3))):
        for length, b in zip((4096, 8192), counts):
            label = f"{group}_{length}"
            cap = read(f"capacity_retry/capacity_{label}.json")
            audit = read(f"capacity_retry/{label}_audit.json")
            assert cap["resident"] and not cap["preempt"] and cap["b"] == b
            assert cap["stored"] <= 5 << 30
            assert cap["next_required"] > cap["next_budget"]
            assert audit["after_cleanup"] == [cap["count"] - 1] * 2


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O for verification")
    check_archive()
    check_gpu_records()
    print("OK: 261 generation batches, 192 fixed histories, 16 replay files, "
          "18 timing series and 4 capacity checks")
