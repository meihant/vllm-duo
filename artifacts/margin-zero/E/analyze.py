"""Verify pre-override replay, matched generations, and separated timing runs."""
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent / "results"


def load(label):
    return json.loads((root / (label + ".json")).read_text())


replay = load("replay")
details = replay["details"]
assert details["flips"] == 0 and details["rows"] == replay["tokens"]
print("replay:", details)
reference = load("1C")
medians = {}
for group in "CDE":
    runs = [load(f"{i}{group}") for i in range(1,4)]
    for r in runs:
        assert r["diagnostic"] is None
        assert r["commit"] == reference["commit"]
        for k in ("input_sha256", "token_digest", "tokens", "lengths", "small_bytes", "large_bytes"):
            assert r[k] == reference[k], k
        assert r["large_commits"] == r["large_positions"] == r["recompute_positions"] == 0
        assert r["peak_active"] == 512
    times = [r["seconds"] for r in runs]
    m = statistics.median(times)
    medians[group] = m
    print(group, times, "median", m, "tok/s", reference["tokens"]/m)
for g in "CE":
    p = load("profile-"+g)
    assert p["token_digest"] == reference["token_digest"] == replay["token_digest"]
    assert p["details"]["calls"] == details["steps"]
    print(g,"profile:",p["details"])
c,e,d = [medians[k] for k in "CED"]
print("wall saved",c-e,"fraction",1-e/c,"throughput gain",c/e-1,
      "E-D",e-d,"recovered",(c-e)/(c-d))
