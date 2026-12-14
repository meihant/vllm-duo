"""Ensure deferred inputs are read only at the captured public boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

from vllm.v1.core.sched.output import SchedulerOutput
from vllm_dual.router import LARGE
from vllm_dual.state import DualRequestState
from vllm_dual.worker import DualWorker


def test_trace_excludes_the_just_accepted_token():
    request = SimpleNamespace(prompt_token_ids=[1, 2], output_token_ids=[3, 4, 5])
    assert DualWorker._history_slice(request, 0, 4) == [1, 2, 3, 4]
    assert DualWorker._history_slice(request, 1, 3) == [2, 3]
    assert DualWorker._history_slice(request, 3, 4) == [4]
    assert request.prompt_token_ids == [1, 2]
    assert request.output_token_ids == [3, 4, 5]


def test_large_input_built_only_on_first_call_and_after_eviction():
    request = SimpleNamespace(
        prompt_token_ids=[1, 2], output_token_ids=[3, 4], sampling_params=None, pooling_params=None,
        lora_request=None,
    )
    cached = {}
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(requests={"a": request}),
        large_model_runner=SimpleNamespace(requests=cached),
        grpo_router=object(),
        _history_slice=Mock(wraps=DualWorker._history_slice),
    )
    metadata = SimpleNamespace(large_block_ids=([7],))
    base = SchedulerOutput.make_empty()

    def build(before):
        state = DualRequestState(small_num_computed_tokens=4, large_num_computed_tokens=before)
        plan = state.plan(4, LARGE)
        return DualWorker._make_lazy_large_output(worker, base, ["a"], {"a": (plan, metadata)})

    first = build(0)
    assert first.scheduled_new_reqs[0].prompt_token_ids == [1, 2, 3, 4]
    cached["a"] = SimpleNamespace(block_ids=([7],), output_token_ids=[4])
    assert build(3).num_scheduled_tokens == {"a": 1}
    worker._history_slice.assert_called_once_with(request, 0, 4)
    cached.clear()
    assert build(0).scheduled_new_reqs[0].prompt_token_ids == [1, 2, 3, 4]
    assert worker._history_slice.call_count == 2
