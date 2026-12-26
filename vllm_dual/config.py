"""Configuration shared by dual-model experiment components."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_LARGE_THRESHOLD = 0.5


def validate_large_threshold(value: float) -> float:
    if not 0.1 <= value <= 0.9:
        raise ValueError("router_large_threshold must be in [0.1, 0.9]")
    return value


def add_grpo_threshold_args(parser: argparse.ArgumentParser) -> None:
    def probability(text: str) -> float:
        try:
            return validate_large_threshold(float(text))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    def small_large_pair(text: str) -> float:
        parts = text.split("/")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError("expected SMALL/LARGE, e.g. 0.4/0.6")
        small, large = map(probability, parts)
        if not math.isclose(small + large, 1.0, rel_tol=0, abs_tol=1e-9):
            raise argparse.ArgumentTypeError("SMALL/LARGE probabilities must sum to 1")
        return large

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--router-large-threshold",
        type=probability,
        default=DEFAULT_LARGE_THRESHOLD,
        help="Use large above this GRPO probability (0.1–0.9, default 0.5).",
    )
    group.add_argument(
        "--router-thresholds",
        type=small_large_pair,
        metavar="SMALL/LARGE",
        dest="router_large_threshold",
        default=argparse.SUPPRESS,
        help="Equivalent SMALL/LARGE boundary, e.g. 0.4/0.6.",
    )


_CANARY_OPTIONS = (
    "incremental_penalty",
    "incremental_blocks",
    "reuse_packed_history",
    "compact_steps",
    "overlap_sampling",
)


@dataclass(frozen=True)
class DualModelConfig:
    enabled: bool = False
    large_model: str = "Qwen/Qwen3-8B"
    router_seed: int = 17
    p_large: float = 0.10
    mode: str = "sync"
    sync_forward_enabled: bool = False
    forced_routes: list[int] | None = None
    large_min_batch_size: int = 1
    large_max_wait_steps: int = 1
    small_kv_cache_bytes: int = 1120 << 20
    large_kv_cache_bytes: int = 1440 << 20
    trace_path: str | None = "artifacts/traces/dual.jsonl"
    router_checkpoint: str | None = None
    router_type: str = "grpo"
    router_source: str | None = None
    router_large_threshold: float = DEFAULT_LARGE_THRESHOLD
    queue_large: bool = False
    merge_route_readback: bool | None = None
    large_prefix_cache: bool = False
    margin_delta: float | None = None
    force_margin_small: bool = False
    merge_margin_readback: bool = False
    margin_v4: bool = False
    # Queued worker routing counts private input positions, including catch-up.
    # None keeps the original 2 * max_num_seqs and V4 grace behavior.
    queued_flush_positions: int | None = None
    queued_wait_rounds: int | None = None

    # All additions are keyword-only. Existing positional calls keep their layout.
    auto_split_kv_cache: bool = field(default=False, kw_only=True)
    incremental_penalty: bool | None = field(default=None, kw_only=True)
    incremental_blocks: bool | None = field(default=None, kw_only=True)
    reuse_packed_history: bool | None = field(default=None, kw_only=True)
    compact_steps: bool | None = field(default=None, kw_only=True)
    overlap_sampling: bool | None = field(default=None, kw_only=True)

    exp_small_packed_history: bool = field(default=False, kw_only=True)
    exp_skip_prompt: bool = field(default=False, kw_only=True)
    exp_shared: bool = field(default=False, kw_only=True)
    exp_overlap: bool = field(default=False, kw_only=True)
    exp_policy: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        if type(self.auto_split_kv_cache) is not bool:
            raise ValueError("auto_split_kv_cache must be a boolean")
        queued_canary = (
            self.queue_large
            and self.router_type == "canary_native_three_margin"
            and not self.large_prefix_cache
        )
        if self.merge_route_readback is None:
            object.__setattr__(self, "merge_route_readback", queued_canary)
        active = queued_canary and self.merge_route_readback
        for key in ("exp_small_packed_history","exp_skip_prompt","exp_shared","exp_overlap"):
            if type(getattr(self,key)) is not bool or (getattr(self,key) and not active):
                raise ValueError(key)
        if self.exp_policy and not active:
            raise ValueError("requires queued Canary")
        for name in _CANARY_OPTIONS:
            value = getattr(self, name)
            if value is None:
                object.__setattr__(self, name, active)
            elif type(value) is not bool:
                raise ValueError(f"{name} must be a boolean")
            elif value and not active:
                raise ValueError(
                    f"{name} requires queued Canary, merged route readback "
                    "and no private prefix cache"
                )

        # Keep the original V4 CLI, grace round and deferred history. Route
        # its fixed policy through the same fused path as phase 2.
        if self.margin_v4:
            if self.margin_delta not in (None, 0.2) or self.force_margin_small:
                raise ValueError("Margin V4 requires a fixed delta of 0.2")
            object.__setattr__(self, "margin_delta", 0.2)
            object.__setattr__(self, "merge_margin_readback", True)
        external = {"comb_jellies", "canary_native_three_margin"}
        if self.router_type not in external | {
            "grpo",
            "entropy",
            "r2r",
            "citer",
            "collm",
        }:
            raise ValueError(f"Unsupported router_type: {self.router_type}")
        if self.router_type in external and not (
            self.router_checkpoint and self.router_source
        ):
            raise ValueError("This router requires router_checkpoint and router_source")
        if self.router_type in {"r2r", "citer"} and not self.router_checkpoint:
            raise ValueError(f"{self.router_type} requires router_checkpoint")
        if self.router_type in {"entropy", "collm"} and self.router_checkpoint:
            raise ValueError(
                f"{self.router_type} does not use a separate router_checkpoint"
            )
        if self.router_type == "comb_jellies" and (
            self.router_large_threshold != 0.5 or self.merge_route_readback
        ):
            raise ValueError(
                "Comb-Jellies uses greedy span decisions and does not support "
                "merged route readback"
            )
        if self.merge_route_readback and not (
            self.queue_large and self.has_token_router
        ):
            raise ValueError("Merged route readback requires queued token routing")
        if self.router_type == "grpo":
            validate_large_threshold(self.router_large_threshold)
        elif self.router_type == "entropy":
            if (
                not math.isfinite(self.router_large_threshold)
                or self.router_large_threshold < 0
            ):
                raise ValueError(
                    "Entropy threshold must be finite and nonnegative (nats)"
                )
        elif not 0 <= self.router_large_threshold <= 1:
            raise ValueError("router_large_threshold must be in [0, 1]")
        if self.large_prefix_cache and not self.queue_large:
            raise ValueError("Private prompt caching requires queued 8B execution")
        if self.merge_margin_readback and (
            self.margin_delta is None or self.force_margin_small
        ):
            raise ValueError("Merged readback requires real margin decisions")
        if self.force_margin_small and self.margin_delta is None:
            raise ValueError("force_margin_small requires a margin router")
        if self.margin_delta is not None and (
            not 0 <= self.margin_delta <= 1
            or self.has_token_router
            or not self.queue_large
            or not self.enabled
            or not self.sync_forward_enabled
            or self.mode != "lazy"
            or self.forced_routes is not None
        ):
            raise ValueError(
                "Margin routing requires queued lazy mode and delta in [0,1]"
            )
        if self.queue_large and not self.routes_in_worker:
            raise ValueError(
                "Queued routing needs a token policy, checkpoint or margin_delta"
            )
        if self.has_token_router and (
            not self.enabled
            or not self.sync_forward_enabled
            or self.mode != "lazy"
            or self.forced_routes is not None
        ):
            raise ValueError(
                "Token routing requires lazy dual forward without forced routes"
            )
        if self.mode not in {"disabled", "sync", "lazy"}:
            raise ValueError(f"unsupported dual-model mode: {self.mode}")
        if not 0.0 <= self.p_large <= 1.0:
            raise ValueError("p_large must be in [0, 1]")
        if self.small_kv_cache_bytes <= 0 or self.large_kv_cache_bytes <= 0:
            raise ValueError("KV cache byte budgets must be positive")
        for name in ("queued_flush_positions", "queued_wait_rounds"):
            value = getattr(self, name)
            if value is not None:
                if not self.queue_large or type(value) is not int or value < 1:
                    raise ValueError(f"{name} requires queue_large and a positive integer")
        if self.large_min_batch_size <= 0:
            raise ValueError("large_min_batch_size must be positive")
        if self.large_max_wait_steps <= 0:
            raise ValueError("large_max_wait_steps must be positive")
        if self.forced_routes is not None and any(
            route not in (0, 1) for route in self.forced_routes
        ):
            raise ValueError("forced routes must contain only 0 (small) or 1 (large)")

    @property
    def has_token_router(self) -> bool:
        # GRPO without a checkpoint is the legacy deterministic test path.
        return self.router_type != "grpo" or bool(self.router_checkpoint)

    @property
    def routes_in_worker(self) -> bool:
        return self.has_token_router or self.margin_delta is not None

    @property
    def grpo_variant(self) -> str:
        if self.margin_v4:
            return "v4"
        if self.merge_route_readback:
            return "v3"
        return "v2" if self.queue_large else "v1"

    @classmethod
    def from_additional_config(cls, additional_config: Any) -> DualModelConfig:
        if not isinstance(additional_config, dict):
            return cls()
        value = additional_config.get("dual_model", {})
        if not isinstance(value, dict):
            raise TypeError("additional_config['dual_model'] must be a dict")
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        values = {k:v for k,v in asdict(self).items() if v or not k.startswith("exp_")}
        if self.auto_split_kv_cache:
            del values["small_kv_cache_bytes"], values["large_kv_cache_bytes"]
        else:
            del values["auto_split_kv_cache"]
        # Preserve the legacy wire format unless an option overrides its default.
        default = (
            self.queue_large and self.merge_route_readback
            and self.router_type == "canary_native_three_margin"
            and not self.large_prefix_cache
        )
        for name in _CANARY_OPTIONS:
            if values[name] == default:
                del values[name]
        return values
