import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_dual.config import DualModelConfig
from vllm_dual.configured import load_config, server_command
from vllm_dual.routers import CanaryMarginRouter, load_source


@pytest.mark.parametrize(
    "router_type",
    [
        "comb_jellies",
        "canary_native_three_margin",
        "grpo",
        "entropy",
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


def test_canary_features_threshold_and_batch_order():
    class Head:
        config = {"top_k": 2}

        def __call__(self, features):
            self.features = features
            return features[:, 0].float()

    embedding = torch.tensor([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    hidden = torch.tensor([[-1.0, 7.0], [0.0, 8.0], [1.0, 9.0]])
    logits = torch.tensor([[1.0, 4.0, 2.0], [5.0, 2.0, 3.0], [1.0, 2.0, 6.0]])
    router = CanaryMarginRouter.__new__(CanaryMarginRouter)
    router.head = Head()
    router.threshold = 0.5
    router.runner = SimpleNamespace(
        execute_model_state=SimpleNamespace(logits=logits),
        model=SimpleNamespace(embed_input_ids=lambda ids: embedding[ids]),
    )
    assert router.decide(["c", "a", "b"], hidden) == [0, 1, 1]
    # Explicit expected features check the candidate embedding and descending logits.
    torch.testing.assert_close(
        router.head.features,
        torch.tensor(
            [
                [-1.0, 7.0, 4.0, 2.0, 20.0, 21.0],
                [0.0, 8.0, 5.0, 3.0, 10.0, 11.0],
                [1.0, 9.0, 6.0, 2.0, 30.0, 31.0],
            ],
            dtype=torch.float16,
        ),
    )
    router.threshold = 1.0
    assert router.decide_device(["c", "a", "b"], hidden).tolist() == [0, 0, 0]
    with pytest.raises(ValueError, match="one hidden state"):
        router.decide(["c"], hidden)


def test_missing_external_source_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Router source file not found"):
        load_source(tmp_path, "missing.py", "missing_router")


@pytest.mark.parametrize("nested", [False, True])
def test_canary_accepts_repository_and_adapter_roots(tmp_path, nested):
    adapter = tmp_path / "tools/vllm_duo" if nested else tmp_path
    source = adapter / "hf_eval/code/all_states/comb_jellies/r2r_disagreement_head.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "from types import SimpleNamespace\n"
        "def load(checkpoint, device):\n"
        "    return SimpleNamespace(config={'hidden_dim': 8}, include_entropy=False), {}\n"
    )
    cfg = SimpleNamespace(
        router_source=str(tmp_path),
        router_checkpoint="head.pt",
        router_large_threshold=0.2,
    )
    head = CanaryMarginRouter(cfg, 8, "cpu", None)
    assert head.threshold == 0.2
