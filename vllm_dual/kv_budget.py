"""Size the two KV pools in units of one fully populated request."""


def request_bytes(config, specs, groups):
    # Account for page alignment, hybrid group padding and layer-specific
    # windows. As in vLLM's concurrency calculation, groups share page pools.
    if not groups:
        raise ValueError("Dual decoding requires KV cache on both runners")
    if len(groups) == 1:
        return sum(spec.max_memory_usage_bytes(config) for spec in specs.values())
    width = max(len(group.layer_names) for group in groups)
    return width * sum(
        group.kv_cache_spec.max_memory_usage_bytes(config) for group in groups
    )


def split_kv_cache_bytes(total, small, large):
    """Split an integer byte budget in proportion to per-request KV use."""
    if min(total, small, large) <= 0:
        raise ValueError("KV budget and both request sizes must be positive")
    small_budget = total * small // (small + large)
    return small_budget, total - small_budget
