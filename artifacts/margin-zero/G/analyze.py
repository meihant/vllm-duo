"""Verify the six observations and report the paired real-routing comparison."""
import json
from pathlib import Path
from statistics import median

results = Path(__file__).resolve().parent / "results"
runs = {g: [json.loads((results / f"{i}{g}.json").read_text()) for i in (1, 2, 3)]
        for g in ("E", "G")}
reference = runs["E"][0]
audit_e = reference["details"]
audit_g = runs["G"][0]["details"]
assert audit_e["route_d2h_events"] and not audit_g["route_d2h_events"]
assert audit_e["warmup_actions_tokens_sha256"] == audit_g["warmup_actions_tokens_sha256"]
assert audit_g["small_kv_after"] > audit_g["small_kv_before"]
assert audit_g["output_before"] == audit_g["output_deferred"] == audit_g["output_flushed"] - 1
assert audit_g["private_8b_token"] == audit_g["public_token"]
for group, group_runs in runs.items():
    for r in group_runs:
        assert r["group"] == {"G": "G", "E": "E-real"}[group]
        for k in ("commit", "token_digest", "input_sha256", "lengths", "tokens", "large_commits",
                  "large_forwards", "large_positions", "small_bytes", "large_bytes"):
            assert r[k] == reference[k], k
        assert r["peak_active"] == 512 and r["recompute_positions"] == 0
        assert 0 < r["large_commits"] < r["tokens"] and r["large_forwards"] > 0
        if group == "G":
            assert r["details"]["merged_readbacks"] == audit_g["merged_readbacks"] > 0
    for metric in ("seconds", "tok_s"):
        values = [r[metric] for r in group_runs]
        print(group, metric, values, "median", median(values), "range", (min(values), max(values)))
e, g = (median(r["seconds"] for r in runs[k]) for k in ("E", "G"))
print("median seconds saved", e-g, "throughput change (%)", 100*(e/g-1))
print("paired difference (seconds)", [a["seconds"]-b["seconds"] for a,b in zip(runs["E"], runs["G"])])
print("large share (%)", 100*reference["large_commits"]/reference["tokens"])
