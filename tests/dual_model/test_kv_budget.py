"""CPU checks for KV sizing independent of model names and route policies."""

import json
from types import SimpleNamespace

import pytest

from vllm_dual.config import DualModelConfig
from vllm_dual.configured import load_config
from vllm_dual.kv_budget import request_bytes, split_kv_cache_bytes


def spec(size):
    return SimpleNamespace(max_memory_usage_bytes=lambda config: size * config.length)


def cost(layers, heads=8, dim=128, dtype_bytes=2):
    page = spec(2 * heads * dim * dtype_bytes)
    return request_bytes(
        SimpleNamespace(length=8192), dict.fromkeys(range(layers), page), [object()]
    )


def test_qwen_equal_token_capacity():
    gib = 1 << 30
    for layers, total, expected in [(36, 16, (7, 9)), (64, 23, (7, 16))]:
        small, large = cost(28), cost(layers)
        budgets = split_kv_cache_bytes(total * gib, small, large)
        assert budgets == tuple(n * gib for n in expected)
        assert budgets[0] // small == budgets[1] // large == 8


def test_variable_head_width_and_group_padding():
    assert split_kv_cache_bytes(101, cost(4), cost(4, heads=16, dim=256)) == (20, 81)
    groups = [
        SimpleNamespace(layer_names=["a", "b"], kv_cache_spec=spec(3)),
        SimpleNamespace(layer_names=["c"], kv_cache_spec=spec(2)),
    ]
    assert request_bytes(SimpleNamespace(length=8), {}, groups) == 2 * (3 + 2) * 8
    with pytest.raises(ValueError):
        split_kv_cache_bytes(100, 0, 1)


def test_json_split_uses_total_and_preserves_manual_budgets(tmp_path):
    path = tmp_path / "config.json"
    opts = dict(
        enabled=True, sync_forward_enabled=True, mode="lazy", router_type="entropy"
    )
    cfg = dict(
        model="small",
        kv_cache_memory_bytes=1 << 30,
        additional_config={"dual_model": opts},
    )

    def read():
        path.write_text(json.dumps(cfg))
        values = load_config(path)
        assert values["kv_cache_memory_bytes"] == 1 << 30
        return DualModelConfig.from_additional_config(values["additional_config"])

    auto = read()
    assert auto.auto_split_kv_cache
    assert not {"small_kv_cache_bytes", "large_kv_cache_bytes"} & auto.to_dict().keys()
    opts.update(small_kv_cache_bytes=128 << 20, large_kv_cache_bytes=896 << 20)
    manual = read()
    assert not manual.auto_split_kv_cache
    assert (manual.small_kv_cache_bytes, manual.large_kv_cache_bytes) == (
        128 << 20,
        896 << 20,
    )
    with pytest.raises(ValueError, match="boolean"):
        DualModelConfig(auto_split_kv_cache="false")
