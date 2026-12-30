"""Graph sizing, in-process speculation and shared text vocabulary boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize(
    "enabled, explicit, custom, eager, expected",
    [
        (False, None, None, False, 32),
        (True, None, None, False, 1024),
        (True, 256, None, False, 256),
        (True, None, [1, 4, 8], False, 8),
        (True, None, None, True, 0),
    ],
)
def test_capture_limit(enabled, explicit, custom, eager, expected):
    from vllm.config import VllmConfig
    from vllm.config.compilation import CUDAGraphMode

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=eager),
        additional_config={"dual_model": {"enabled": enabled}},
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            max_cudagraph_capture_size=explicit,
            cudagraph_capture_sizes=custom,
            post_init_cudagraph_sizes=Mock(),
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=32768),
    )
    VllmConfig._set_cudagraph_sizes(config)
    assert config.compilation_config.max_cudagraph_capture_size == expected


def test_in_process_scheduler_receives_drafts():
    from vllm.v1.engine.core_client import InprocClient

    core = Mock()
    core.step_fn.return_value = ({0: "tokens"}, True)
    assert InprocClient.get_output(SimpleNamespace(engine_core=core)) == "tokens"
    core.post_step.assert_called_once_with(True)


def test_penalty_opt_in_only_for_greedy_speculation():
    from vllm.sampling_params import SamplingParams
    from vllm.v1.spec_decode.utils import is_spec_decode_unsupported

    params = SamplingParams(temperature=0, repetition_penalty=1.15)
    assert is_spec_decode_unsupported(params)
    params.extra_args = {"draft_aware_penalty": True}
    assert not is_spec_decode_unsupported(params)
    params.frequency_penalty = 0.1
    assert is_spec_decode_unsupported(params)
    params.frequency_penalty = 0.0
    params.temperature = 0.5
    assert is_spec_decode_unsupported(params)


def test_gemma_shared_vocab_and_text_only_sampling(monkeypatch):
    from vllm_dual import worker

    small = SimpleNamespace(
        model_type="gemma3_text", eos_token_id=[1, 106], bos_token_id=2, vocab_size=4
    )
    small.get_text_config = lambda: small
    large = SimpleNamespace(
        model_type="gemma3",
        eos_token_id=[1, 106],
        image_token_index=4,
        get_text_config=lambda: SimpleNamespace(
            model_type="gemma3_text", vocab_size=8, bos_token_id=2
        ),
    )
    monkeypatch.setattr(
        worker.AutoConfig, "from_pretrained", {"s": small, "l": large}.get
    )
    monkeypatch.setattr(
        worker.AutoTokenizer,
        "from_pretrained",
        lambda _: SimpleNamespace(get_vocab=lambda: {"a": 0, "<image_soft_token>": 4}),
    )
    w = worker.DualWorker.__new__(worker.DualWorker)
    w.model_config = SimpleNamespace(model="s")
    w.dual_model_config = SimpleNamespace(large_model="l", router_type="entropy")
    w.shared_text_vocab = None
    w._check_model_compatibility()
    assert w.shared_text_vocab == 4
    logits = torch.arange(8).float().view(1, -1)
    assert w._mask_nontext(logits).shape == (1, 4)
    assert logits.argmax().item() == 3
    large.eos_token_id = [2]
    with pytest.raises(ValueError, match="eos_token_id"):
        w._check_model_compatibility()


@pytest.mark.parametrize("setting, calls", [(None, 1), ("0", 0), ("1", 1)])
def test_optional_flashinfer_autotune(monkeypatch, setting, calls):
    """Turning off the full profiling pass preserves the attention warmup."""
    from vllm.model_executor.warmup import kernel_warmup as warmup

    name = "VLLM_ENABLE_FLASHINFER_AUTOTUNE"
    if setting is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, setting)
    monkeypatch.setattr(warmup, "is_deep_gemm_supported", lambda: False)
    monkeypatch.setattr(warmup, "has_flashinfer", lambda: True)
    monkeypatch.setattr(warmup, "current_platform", Mock(has_device_capability=lambda _: True))
    tune = Mock()
    monkeypatch.setattr(warmup, "flashinfer_autotune", tune)
    runner = Mock(is_pooling_model=False)
    runner.attn_groups = [[Mock(backend=Mock(get_name=lambda: "FLASHINFER"))]]
    warmup.kernel_warmup(SimpleNamespace(model_runner=runner))
    assert tune.call_count == calls
    runner._dummy_run.assert_called_once_with(
        num_tokens=16, skip_eplb=True, is_profile=True,
        force_attention=True, create_mixed_batch=True,
    )
