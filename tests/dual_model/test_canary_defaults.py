"""Compatibility and default behavior of queued Canary inference."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_dual.config import DualModelConfig
from vllm_dual.configured import load_config


OPTIONS = {
    "incremental_penalty",
    "incremental_blocks",
    "reuse_packed_history",
    "compact_steps",
    "overlap_sampling",
}


def canary(**kwargs):
    values = dict(
        enabled=True,
        sync_forward_enabled=True,
        mode="lazy",
        queue_large=True,
        router_type="canary_native_three_margin",
        router_source="canary",
        router_checkpoint="head.pt",
    )
    values.update(kwargs)
    return DualModelConfig(**values)


def test_canary_example_activates_five_defaults_without_extra_keys():
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/routers/canary_native_three_margin.json"
    )
    opts = load_config(path)["additional_config"]
    cfg = DualModelConfig.from_additional_config(opts)
    assert cfg.merge_route_readback
    assert all(getattr(cfg, k) for k in OPTIONS)
    assert not OPTIONS.intersection(opts["dual_model"])
    assert cfg.auto_split_kv_cache
    assert cfg == canary(
        auto_split_kv_cache=True,
        router_source=cfg.router_source,
        router_checkpoint=cfg.router_checkpoint,
        large_model=cfg.large_model,
        large_min_batch_size=cfg.large_min_batch_size,
        large_max_wait_steps=cfg.large_max_wait_steps,
    )


@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_explicit_opt_out_round_trips(name):
    assert (
        inspect.signature(DualModelConfig).parameters[name].kind
        == inspect.Parameter.KEYWORD_ONLY
    )
    cfg = canary(**{name: False})
    assert not getattr(cfg, name)
    assert all(getattr(cfg, k) for k in OPTIONS - {name})
    assert DualModelConfig.from_additional_config({"dual_model": cfg.to_dict()}) == cfg
    with pytest.raises(ValueError, match="boolean"):
        canary(**{name: "false"})


def test_legacy_paths_are_unchanged():
    for cfg in (
        DualModelConfig(),
        canary(queue_large=False),
        canary(merge_route_readback=False),
        canary(large_prefix_cache=True),
        canary(
            router_type="entropy", router_checkpoint=None, merge_route_readback=True
        ),
    ):
        assert not any(getattr(cfg, k) for k in OPTIONS)
        assert not OPTIONS.intersection(cfg.to_dict())
    with pytest.raises(ValueError, match="incremental_blocks"):
        canary(large_prefix_cache=True, incremental_blocks=True)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for the repetition kernel"
)
@pytest.mark.parametrize("include_prompt", [False, True])
def test_repetition_penalty_after_reordering_and_eviction(include_prompt):
    from vllm_dual.incremental_penalty import IncrementalPenalty

    requests = {
        key: SimpleNamespace(prompt_token_ids=[8, 9], output_token_ids=[])
        for key in "abc"
    }
    state = IncrementalPenalty(
        SimpleNamespace(requests=requests), 2, include_prompt=include_prompt
    )
    for step, ids in enumerate(("ab", "ba", "bc", "ab", "cb")):
        if step == 3:
            requests["b"].output_token_ids = []
        factors = torch.tensor([1.15, 1.25], device="cuda")
        x = torch.randn((2, 1031), device="cuda")
        expected = x.clone()
        for i, rid in enumerate(ids):
            tokens = requests[rid].output_token_ids
            tokens.append((step * 13 + i) % 1031)
            indices = list(set(tokens + ([8, 9] if include_prompt else [])))
            values = x[i, indices]
            expected[i, indices] = torch.where(
                values > 0, values / factors[i], values * factors[i]
            )
        torch.testing.assert_close(
            state.apply(x, ids, factors), expected, rtol=0, atol=0
        )
