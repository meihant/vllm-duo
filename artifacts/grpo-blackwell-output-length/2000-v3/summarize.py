"""Check apples-to-apples measurements before comparing the three medians."""
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
groups = {name: json.loads((root / name / "result.json").read_text()) for name in ("v2", "v3", "large")}
v2, v3, native = groups.values()
for name, data in groups.items():
    assert data["batch"] == 256 and data["requests"] == 1024
    assert data["output_tokens"] == 2000 and data["total_output_tokens"] == 2048000
    assert data["input_sha256"] == v3["input_sha256"] and data["max_model_len"] == 2128
    assert data["kv_budget_gib"] == 64 and not data["large_prefix_cache"]
    if name != "large":
        assert data["variant"] == name and data["router_large_threshold"] == 0.6475
        assert (data["small_kv_bytes"], data["large_kv_bytes"]) == (v3["small_kv_bytes"], v3["large_kv_bytes"])
    runs = data["runs"]
    assert [r["rep"] for r in runs] == [0, 1, 2]
    assert all(r["peak_active_decode"] == r["peak_decode_rows"] == 256 for r in runs)
    rates = [r["tok_s"] for r in runs]
    assert median(rates) == data["median_tok_s"]
    print(name, "tok/s median", round(median(rates), 2), "range", round(min(rates), 2), round(max(rates), 2),
          "large route %", round(100*median(r["large_route_fraction"] for r in runs), 3),
          "preemptions", [r["preemptions"] for r in runs])
for a,b in zip(v2["runs"], v3["runs"]):
    for k in ("output_sha256", "large_outputs", "large_calls", "large_positions", "preemptions", "resumptions"):
        assert a[k] == b[k], (k,a[k],b[k])
for label, baseline in (("V2",v2),("native 8B",native)):
    ratio = v3["median_tok_s"]/baseline["median_tok_s"]
    print(f"V3 / {label}: {ratio:.4f}x ({100*(ratio-1):+.2f}%)")
