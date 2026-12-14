"""Summarize formal observations and verify the matched routing comparisons."""
import json
from collections import Counter
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent / "results"


def read(name):
    return json.loads((root / f"{name}.json").read_text())


groups = {g: [read(f"{i}{g}") for i in range(1, 4)] for g in "ABCDEFGR"}
reference = groups["C"][0]
real = groups["R"][0]
print("Tesla V100-PCIE-32GB, GSM8K questions 1–32, B=32, context 1024, "
      "max batched tokens 4096, FP16, greedy, repetition penalty 1.15, delta 0.2.")
print("Each observation uses a fresh engine and a 32-token warmup. Three rotated rounds "
      "share controls. R denotes E with real routing. G also uses real routing.")
print("KV storage (bytes)", {g: (rows[0]["small_bytes"], rows[0]["large_bytes"])
                             for g, rows in groups.items()})
for g, rows in groups.items():
    expected = real if g in "GR" else reference
    for row in rows:
        assert row["group"] == ("E-real" if g == "R" else g)
        assert row["input_sha256"] == reference["input_sha256"]
        assert row["commit"] == "2645e61089cb372851024b1811d3f92c6ee0d754"
        for key in ("tokens", "lengths", "token_digest", "large_forwards", "large_positions",
                    "large_commits", "finish_reasons"):
            assert row[key] == expected[key], (g, key)
        assert row["peak_active"] == 32
        assert row["preemptions"] == row["resumptions"] == row["recompute_positions"] == 0
    rates = [r["tok_s"] for r in rows]
    times = [r["seconds"] for r in rows]
    print(f"{g:2} {median(rates):8.2f} tok/s [{min(rates):.2f}, {max(rates):.2f}]"
          f"  {median(times):7.4f} s  individual {[round(x, 4) for x in times]}")
for row in (reference, real):
    print(row["group"], row["tokens"], Counter(row["finish_reasons"]),
          row["large_commits"], row["large_forwards"], row["large_positions"], row["token_digest"])
times = {g: median(r["seconds"] for r in rows) for g, rows in groups.items()}
for before, after in ("AB", "AC", "BC", "CD", "BD", "CE", "EF", "DF", "RG"):
    a, b = times[before], times[after]
    paired = [round(i["seconds"] - j["seconds"], 4)
              for i, j in zip(groups[before], groups[after])]
    print(f"{before} to {after}: median time difference {a-b:+.4f} s, "
          f"throughput {(a/b-1)*100:+.2f}%, seconds saved by round {paired}")
replay = read("replay")
assert replay["token_digest"] == reference["token_digest"]
details = replay["details"]
assert details["flips"] == 0 and details["rows"] == reference["tokens"]
for g in "CEF":
    run = read(f"profile-{g}")
    p = run["details"]
    assert run["token_digest"] == reference["token_digest"]
    assert p["calls"] == details["steps"]
    assert p["route_readbacks"] == (0 if g == "F" else p["calls"])
    if g == "F":
        assert p["decisions"] == reference["tokens"] and p["raw_large"] == details["raw_large"]
    print("profile", g, p)
print("replay", details)
e, g = (groups[tag][0]["details"] for tag in "RG")
assert e["route_d2h_events"] and not g["route_d2h_events"]
assert e["warmup_actions_tokens_sha256"] == g["warmup_actions_tokens_sha256"]
assert g["small_kv_after"] > g["small_kv_before"]
assert g["output_before"] == g["output_deferred"] == g["output_flushed"] - 1
assert g["public_token"] == g["private_8b_token"]
assert all(r["details"]["merged_readbacks"] == g["merged_readbacks"] > 0 for r in groups["G"])
print("G audit", g)
