"""Ensure deferred inputs are read only at the captured public boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

from vllm.v1.core.sched.output import SchedulerOutput
from vllm_dual.routers import LARGE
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


def test_host_and_device_routes_plan_identical_deferred_rows():
    import torch
    from vllm_dual.config import DualModelConfig
    from vllm_dual.scheduler_output import DualStepMetadata

    for routes in ([0, 1], torch.tensor([0, 1])):
        worker = DualWorker.__new__(DualWorker)
        worker.dual_model_config = DualModelConfig(
            enabled=True, sync_forward_enabled=True, queue_large=True,
            mode="lazy", router_type="entropy", merge_route_readback=isinstance(routes, torch.Tensor),
        )
        worker._staged_routes = None
        worker.merged_readbacks = 0
        worker._native_token_readback = lambda x: x.tolist()
        worker.dual_request_states = {}
        worker.pending_dual_steps = {}
        worker.model_runner = SimpleNamespace(
            input_batch=SimpleNamespace(req_ids=["a", "b"]),
            requests={rid: SimpleNamespace(prompt_token_ids=[1, 2], output_token_ids=[])
                      for rid in ("a", "b")},
            discard_request_mask=SimpleNamespace(np=[False, False]),
        )
        base = SchedulerOutput.make_empty()
        base.num_scheduled_tokens = {"a": 2, "b": 2}
        meta = {rid: DualStepMetadata(None, 0, 2, 0, 0, ([7],), ([7],)) for rid in ("a", "b")}
        worker._pending_planning = (base, meta, worker._stage_routes(routes))
        assert worker._read_tokens_and_routes(torch.tensor([[7], [8]])) == [[7], []]
        assert worker._pending_planning is None and worker._staged_routes is None
        assert worker.pending_dual_steps["b"][0].large_delta == 2
        assert worker.pending_dual_steps["a"][0].large_delta == 0
