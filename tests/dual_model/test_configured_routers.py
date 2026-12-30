import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_dual.config import DualModelConfig
from vllm_dual.configured import load_config, server_command
from vllm_dual.routers import load_router, load_source


@pytest.mark.parametrize(
    "router_type",
    [
        "comb_jellies",
        "canary_native_three_margin",
        "grpo",
        "entropy",
        "random",
        "force_slm",
        "force_llm",
        "citer",
        "collm",
        "r2r",
    ],
)
def test_local_and_server_share_router_and_engine_settings(router_type):
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / f"examples/routers/{router_type}.json")
    command = server_command(config, "127.0.0.1", 8000)
    additional = json.loads(command[command.index("--additional-config") + 1])
    assert additional == config["additional_config"]
    assert additional["dual_model"]["router_type"] == router_type
    assert command[command.index("--model") + 1] == config["model"]
    assert command[command.index("--max-model-len") + 1] == "2048"
    assert "--no-enable-prefix-caching" in command
    assert "--no-async-scheduling" in command


def test_external_router_configuration_rejects_incompatible_settings():
    base = dict(
        enabled=True,
        mode="lazy",
        sync_forward_enabled=True,
        router_checkpoint="router.pt",
        router_source="source",
    )
    for value in (0.0, 0.5, 1.0):
        DualModelConfig(
            **base,
            router_type="canary_native_three_margin",
            router_large_threshold=value,
        )
    for value in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="threshold"):
            DualModelConfig(
                **base,
                router_type="canary_native_three_margin",
                router_large_threshold=value,
            )
    with pytest.raises(ValueError, match="greedy span"):
        DualModelConfig(**base, router_type="comb_jellies", router_large_threshold=0.6)
    with pytest.raises(ValueError, match="merged route"):
        DualModelConfig(
            **base,
            router_type="comb_jellies",
            queue_large=True,
            merge_route_readback=True,
        )
    with pytest.raises(ValueError, match="router_source"):
        DualModelConfig(router_type="comb_jellies", router_checkpoint="router.pt")
    with pytest.raises(ValueError, match="Unsupported router"):
        DualModelConfig(router_type="typo")


def test_missing_external_source_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Router source file not found"):
        load_source(tmp_path, "missing.py", "missing_router")


@pytest.mark.parametrize("nested", [False, True])
def test_canary_accepts_repository_and_adapter_roots(tmp_path, nested):
    adapter = tmp_path / "tools/vllm_duo" if nested else tmp_path
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "router.py").write_text(
        "def load_router(config, width, device, runner):\n"
        "    return config.router_checkpoint, width, device, runner\n"
    )
    cfg = SimpleNamespace(
        router_type="canary_native_three_margin",
        router_source=str(tmp_path),
        router_checkpoint="head.pt",
    )
    model = SimpleNamespace(hf_config=SimpleNamespace(hidden_size=8))
    assert load_router(cfg, model, "cpu", None) == ("head.pt", 8, "cpu", None)
