"""CPU coverage of the policies used by the vLLM worker."""

from types import SimpleNamespace

import pytest
import torch

from vllm_dual.config import DualModelConfig
from vllm_dual.routers import load_router
from vllm_dual.token_routers import CoLLMRouter, ConfidenceHead, R2RHead


def config(kind, **kwargs):
    return DualModelConfig(
        enabled=True, sync_forward_enabled=True, mode="lazy", router_type=kind, **kwargs
    )


def router(cfg, logits, width=2):
    runner = SimpleNamespace(
        execute_model_state=SimpleNamespace(logits=logits),
        model=SimpleNamespace(embed_input_ids=lambda ids: torch.eye(width)[ids]),
    )
    model = SimpleNamespace(hf_config=SimpleNamespace(hidden_size=width))
    return load_router(cfg, model, "cpu", runner)


def test_normalized_entropy_with_masked_tokens():
    cfg = config(
        "entropy",
        router_large_threshold=0.75,
        queue_large=True,
        merge_route_readback=True,
    )
    assert cfg.routes_in_worker
    logits = torch.zeros(2, 4)
    logits[0, 2:] = -torch.inf
    policy = router(cfg, logits)
    hidden = torch.zeros(2, 2)
    assert policy.decide(["a", "b"], hidden) == [0, 1]
    assert policy.decide_device(["a", "b"], hidden).tolist() == [0, 1]
    with pytest.raises(ValueError, match="one hidden"):
        policy.decide(["a"], hidden)
    for invalid in [-1, 1.1, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="threshold"):
            config("entropy", router_large_threshold=invalid)


def test_collm_uses_defer_before_masking_both_samplers(monkeypatch):
    monkeypatch.setattr(CoLLMRouter, "DEFER", 3)
    small = torch.tensor([[0.0, 1.0, 2.0, 10.0], [2.0, 0.0, 1.0, 0.0]])
    large = torch.tensor([[0.0, 5.0, 1.0, 20.0, 30.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
    policy = router(config("collm"), small)
    assert policy.decide(["a", "b"], torch.zeros(2, 2)) == [1, 0]
    text = policy.mask_text_logits(large)
    policy.mask_text_logits(small)
    assert small.argmax(-1).tolist() == [2, 0]
    assert large.argmax(-1).tolist() == [1, 2]
    assert text.shape == (2, 3)
    assert torch.isneginf(large[:, 3:]).all()
    assert torch.isneginf(small[:, 3:]).all()


def test_collm_validates_shared_ids(monkeypatch):
    monkeypatch.setattr(CoLLMRouter, "DEFER", 2)
    small = SimpleNamespace(vocab_size=3)
    large = SimpleNamespace(vocab_size=5)
    vocab = {"a": 0, "b": 1}
    CoLLMRouter.check_vocab(small, large, {**vocab, "<|defer|>": 2}, vocab)
    for invalid in (vocab, {"a": 1, "b": 0, "<|defer|>": 2}):
        with pytest.raises(ValueError, match="Co-LLM"):
            CoLLMRouter.check_vocab(small, large, invalid, vocab)


def test_citer_low_confidence_selects_large(tmp_path):
    head = ConfidenceHead(2).eval()
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.mlp[0].weight[0, 0] = 1
        head.mlp[1].weight.fill_(1)
        head.mlp[4].weight[0, 0] = 1
        head.linear.weight[0, 0] = -1
    path = tmp_path / "confidence_model.pth"
    torch.save(head.state_dict(), path)
    policy = router(config("citer", router_checkpoint=str(path)), torch.zeros(2, 3))
    assert policy.decide(["b", "a"], torch.eye(2)) == [1, 0]


@torch.inference_mode()
def test_r2r_uses_resident_candidate_and_sorted_raw_logits(tmp_path):
    args = dict(
        hidden_states_size=2,
        logits_size=2,
        hidden_dims=[2, 2],
        expansion_factor=2,
        freeze_lm_head=True,
    )
    head = R2RHead(2, args)
    path = tmp_path / "default_router.pt"
    torch.save(
        dict(
            model_type="HiddenStatesTokenLMHeadLogitsClassifier",
            init_args=args,
            state_dict=head.state_dict(),
        ),
        path,
    )
    logits = torch.tensor([[2.0, 4.0, 3.0], [5.0, 0.0, 1.0]])
    policy = router(config("r2r", router_checkpoint=str(path)), logits)
    received = []
    policy.head.register_forward_pre_hook(lambda _, inputs: received.append(inputs))
    hidden = torch.eye(2)
    output = policy.decide(["b", "a"], hidden)
    h, embedding, top = received[0]
    torch.testing.assert_close(h, hidden)
    torch.testing.assert_close(embedding, hidden.flip(0))
    torch.testing.assert_close(top, torch.tensor([[4.0, 3.0], [5.0, 1.0]]))
    assert output == (head(h, embedding, top) >= 0.5).long().tolist()


@pytest.mark.parametrize("kind", ["r2r", "citer"])
def test_missing_head(kind):
    with pytest.raises(ValueError, match="router_checkpoint"):
        config(kind)


@pytest.mark.parametrize(
    "kind", ["entropy", "collm", "random", "force_slm", "force_llm"]
)
def test_checkpoint_free_worker_cannot_mix_policies(kind):
    with pytest.raises(ValueError, match="router_checkpoint"):
        config(kind, router_checkpoint="wrong.pt")
    with pytest.raises(ValueError, match="Margin routing"):
        config(kind, queue_large=True, margin_v4=True)
    with pytest.raises(ValueError, match="queued"):
        config(kind, merge_route_readback=True)
    with pytest.raises(ValueError, match="lazy"):
        DualModelConfig(router_type=kind)


@pytest.mark.parametrize("kind, expected", [("force_slm", 0), ("force_llm", 1)])
def test_forced_router(kind, expected):
    policy = router(config(kind), torch.randn(3, 5))
    assert policy.decide(["c", "a", "b"], torch.randn(3, 2)) == [expected] * 3


def test_random_tracks_accepted_positions():
    import hashlib

    policy = router(config("random", router_large_threshold=0.4), torch.zeros(2, 4))
    hidden = torch.zeros(2, 2)
    assert policy.decide(["a", "b"], hidden) == [0, 0]
    for step in range(16):
        for rid in ("a", "b"):
            policy.commit(rid, step, 0)
        expected = [
            int(
                int(hashlib.sha256(f"17:{rid}:{step}".encode()).hexdigest()[:16], 16)
                / 2**64
                > 0.6
            )
            for rid in ("b", "a")
        ]
        assert policy.decide_device(["b", "a"], hidden).tolist() == expected
        assert policy.decide(["a", "b"], hidden) == expected[::-1]
    policy.discard("a")
    assert policy.decide(["a"], hidden[:1]) == [0]
