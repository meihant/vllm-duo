"""Adapters for vLLM token and span routers; model execution stays in DualWorker."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import Sequence

SMALL = 0
LARGE = 1
ROUTE_NAMES = {SMALL: "small", LARGE: "large"}


def route_for_position(
    request_id: str,
    output_index: int,
    *,
    seed: int = 17,
    p_large: float = 0.10,
) -> int:
    if output_index < 0:
        raise ValueError("output_index must be non-negative")
    if not 0.0 <= p_large <= 1.0:
        raise ValueError("p_large must be in [0, 1]")
    payload = f"{seed}:{request_id}:{output_index}".encode()
    value = int.from_bytes(blake2b(payload, digest_size=8).digest(), "little")
    u = value / float(1 << 64)
    return LARGE if u < p_large else SMALL


@dataclass(frozen=True)
class DeterministicRouter:
    seed: int = 17
    p_large: float = 0.10
    forced_routes: Sequence[int] | None = None

    def route(self, request_id: str, output_index: int) -> int:
        if self.forced_routes is not None and output_index < len(self.forced_routes):
            route = self.forced_routes[output_index]
            if route not in (SMALL, LARGE):
                raise ValueError(f"invalid forced route: {route}")
            return route
        return route_for_position(
            request_id,
            output_index,
            seed=self.seed,
            p_large=self.p_large,
        )


def load_source(source, relative_path, module_name):
    path = Path(source).expanduser().resolve() / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Router source file not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_router(config, model_config, device, runner):
    from .token_routers import (
        CiterRouter,
        CoLLMRouter,
        EntropyRouter,
        ForceLLMRouter,
        ForceSLMRouter,
        R2RRouter,
        RandomRouter,
    )

    simple = {
        "entropy": EntropyRouter,
        "collm": CoLLMRouter,
        "random": RandomRouter,
        "force_slm": ForceSLMRouter,
        "force_llm": ForceLLMRouter,
    }
    if config.router_type in simple:
        return simple[config.router_type](config, runner)
    if config.router_type == "citer":
        return CiterRouter(config, runner, model_config.hf_config.hidden_size, device)
    if config.router_type == "r2r":
        return R2RRouter(config, runner, model_config.hf_config.hidden_size, device)
    if config.router_type == "grpo":
        from .grpo_router import GrpoRouter

        return GrpoRouter(
            config.router_checkpoint,
            model_config.model,
            model_config.hf_config.hidden_size,
            device,
            large_threshold=config.router_large_threshold,
        )
    if config.router_type == "canary_native_three_margin":
        root = Path(config.router_source).expanduser()
        if (root / "tools/vllm_duo/router.py").is_file():
            root = root / "tools/vllm_duo"
        adapter = load_source(root, "router.py", "_vllm_dual_canary")
        return adapter.load_router(
            config, model_config.hf_config.hidden_size, device, runner
        )
    if config.router_type == "comb_jellies":
        # The published adapter imports its HF policy from the repository root.
        sys.path.insert(0, str(Path(config.router_source).expanduser().resolve()))
        try:
            source = load_source(
                config.router_source, "vllm_span_router.py", "_vllm_dual_span_router"
            )
        finally:
            sys.path.pop(0)
        return source.SpanRouter(
            config.router_checkpoint,
            model_config.hf_config.hidden_size,
            device,
            runner.requests,
        )
    raise ValueError(f"Unsupported router_type: {config.router_type}")
