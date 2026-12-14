import json
from pathlib import Path

root = Path(__file__).resolve().parent
old = json.loads((root.parent / "raw/diag/results/flushes.json").read_text())
rows = json.loads((root / "flushes.json").read_text())
run = json.loads((root / "H-reasons.json").read_text())
reference = json.loads((root.parent / "raw/H/results/1H.json").read_text())
for field in ("large_commits", "large_forwards", "large_positions", "input_sha256",
              "request_token_sha256", "tokens", "preemptions", "peak_active"):
    assert run[field] == reference[field], field
assert len(rows) == len(old) == run["large_forwards"]
assert sum(r["positions"] for r in rows) == run["large_positions"]
assert [r["completed"] for r in rows] == sorted(r["completed"] for r in rows)
assert all(0 <= r["completed"] <= 512 - r["small_ready"] for r in rows)
selected = []
only_wait = []
for new, prior in zip(rows, old):
    counts = new["counts"]
    assert counts == prior["counts"]
    assert sum(p for n, p in counts.values()) == new["positions"]
    kinds = {kind for kind, (n, _) in counts.items() if n}
    if kinds in ({"one"}, {"catchup"}):
        selected.append((new, prior))
        if new["small_ready"] > 0 and new["reasons"] == ["wait_limit"]:
            only_wait.append((new, prior))
for label, items in (("pure subsequent", selected), ("small ready, wait only", only_wait)):
    print(label, len(items), "batches")
    for i, version in enumerate(("H", "previous G")):
        print(version, sum(pair[i]["forward_ms"] for pair in items)/1000, "s")
print("eligible share H", sum(r["forward_ms"] for r,_ in only_wait) /
      sum(r["forward_ms"] for r,_ in selected))
