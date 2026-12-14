"""Write verified length-sweep results as a Markdown table to stdout."""
import json
import statistics
from pathlib import Path


def read_group(root, batch, length, mode):
    path = root / f"b{batch}-o{length}-{mode}" / "result.json"
    data = json.loads(path.read_text())
    total = 4 * batch * length
    assert (data["batch"], data["output_tokens"], data["total_output_tokens"]) == (batch, length, total)
    assert data["mode"] == mode and data["queue_large"] == (mode == "grpo")
    assert not data["large_prefix_cache"] and not data["shared_prompt_prefix"]
    assert data["router_large_threshold"] == 0.6475
    assert [row["rep"] for row in data["runs"]] == [0, 1, 2]
    for row in data["runs"]:
        assert row["peak_decode_rows"] == row["peak_active_decode"] == batch
        assert abs(row["tok_s"] * row["seconds"] - total) < 0.001
        if mode == "large":
            assert row["large_outputs"] == total
            assert row["large_positions"] == 4 * batch * (128 + length - 1)
    assert data["median_tok_s"] == statistics.median(row["tok_s"] for row in data["runs"])
    return data


def main():
    print("# V2 长输出实验\n")
    print("原合成输入 128 token，每组一次提交 4B 条请求，8B 路由阈值 0.6475，关闭前缀缓存。"
          "每组预热一次，取三次端到端输出 tok/s 的中位数。\n")
    print("| B | 每请求输出 | V2 tok/s | 纯 8B tok/s | V2 / 纯 8B | V2 吞吐变化 | V2 实际 8B 占比 |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    hashes = {}
    for batch in (128, 256):
        for length in (32, 128, 512):
            dual, native = [read_group(Path.cwd(), batch, length, mode) for mode in ("grpo", "large")]
            assert dual["input_sha256"] == native["input_sha256"] == hashes.setdefault(batch, dual["input_sha256"])
            assert dual["large_kv_bytes"] == native["large_kv_bytes"]
            rate = statistics.median(row["large_route_fraction"] for row in dual["runs"])
            a, b = dual["median_tok_s"], native["median_tok_s"]
            print(f"| {batch} | {length} | {a:,.1f} | {b:,.1f} | {a/b:.3f}× | {(a/b-1):+.2%} | {rate:.2%} |")


if __name__ == "__main__":
    main()
