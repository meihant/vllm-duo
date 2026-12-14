"""Check the matched observations and decompose the same-round wall-clock gap."""
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
results = root / "results"


def read(name):
    return json.loads((results / (name + ".json")).read_text())


reference = read("1E")
times = {}
for group in "EFD":
    obs = [read(f"{i}{group}") for i in (1, 2, 3)]
    for r in obs:
        for key in ("commit", "tokens", "lengths", "input_sha256", "token_digest", "small_bytes", "large_bytes"):
            assert r[key] == reference[key]
        assert r["group"] == group and r["diagnostic"] is None
        assert r["peak_active"] == 512 and r["tokens"] == 119390
        assert r["recompute_positions"] == r["large_commits"] == r["large_positions"] == 0
    times[group] = [r["seconds"] for r in obs]
    m = median(times[group])
    print(group, times[group], "median seconds", m, "tok/s", reference["tokens"]/m)

te, tf, td = map(median, (times["E"], times["F"], times["D"]))
print("E-F, F-D, E-D", te-tf, tf-td, te-td)
print("paired E-F", [e-f for e,f in zip(times["E"], times["F"])])
print("paired F-D", [f-d for f,d in zip(times["F"], times["D"])])
print("share", (te-tf)/(te-td), "speedup", te/tf)
replay = json.loads((root.parent/"E/results/replay.json").read_text())
for group in "EF":
    p = read("profile-"+group)
    s = p["details"]
    assert p["input_sha256"] == replay["input_sha256"] == reference["input_sha256"]
    assert p["token_digest"] == replay["token_digest"] == reference["token_digest"]
    assert s["calls"] == replay["details"]["steps"] and all(t>0 for t in s["cuda_ms"].values())
    assert s["route_readbacks"] == (s["calls"] if group=="E" else 0)
    if group=="F":
        assert s["decisions"] == reference["tokens"] and s["raw_large"] == replay["details"]["raw_large"]
    print("profile",group,s)
