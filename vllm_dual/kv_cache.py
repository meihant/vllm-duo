"""Compute dual-model KV budgets from the cache layout of each runner."""

from dataclasses import dataclass

from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_kv_cache_configs,
    get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import KVCacheConfig

from .kv_budget import request_bytes, split_kv_cache_bytes


@dataclass
class DualKVCacheConfig(KVCacheConfig):
    """Carry the private pool alongside the public pool to the scheduler."""

    large: KVCacheConfig


def _request_bytes(config, specs):
    # vLLM may unify the page types in-place when hybrid paging is off.
    specs = dict(specs)
    groups = get_kv_cache_groups(config, specs)
    return request_bytes(config, specs, groups)


def build_kv_configs(worker, outer):
    dual = worker.dual_model_config
    small_config = worker.vllm_config
    large_config = worker.large_model_runner.vllm_config
    small_spec = worker.model_runner.get_kv_cache_spec()
    large_spec = worker.large_model_runner.get_kv_cache_spec()
    outer_bytes = sum(t.size for t in outer.kv_cache_tensors)
    small_budget, large_budget = dual.small_kv_cache_bytes, dual.large_kv_cache_bytes
    if dual.auto_split_kv_cache:
        total = small_config.cache_config.kv_cache_memory_bytes or outer_bytes
        small_budget, large_budget = split_kv_cache_bytes(
            total,
            _request_bytes(small_config, small_spec),
            _request_bytes(large_config, large_spec),
        )
    small = get_kv_cache_configs(small_config, [small_spec], [small_budget])[0]
    large = get_kv_cache_configs(large_config, [large_spec], [large_budget])[0]
    small_bytes = sum(t.size for t in small.kv_cache_tensors)
    large_bytes = sum(t.size for t in large.kv_cache_tensors)
    if small_bytes > small_budget or large_bytes > large_budget:
        raise ValueError("Allocated KV pages exceed a runner's budget")
    # The outer config was rounded down to whole small-model pages.
    if small_bytes + large_bytes > outer_bytes + outer_bytes // outer.num_blocks:
        raise ValueError("Split KV allocations exceed the available memory")
    if min(small.num_blocks, large.num_blocks) <= 1:
        raise ValueError("Each KV pool needs a null block and at least one data block")
    return small, large


def scheduler_layout(small, large):
    public = generate_scheduler_kv_cache_config([small])
    return DualKVCacheConfig(
        num_blocks=public.num_blocks,
        kv_cache_tensors=public.kv_cache_tensors,
        kv_cache_groups=public.kv_cache_groups,
        large=generate_scheduler_kv_cache_config([large]),
    )
