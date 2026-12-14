"""Regression tests for queued dual-model scheduling."""

from types import SimpleNamespace
from unittest.mock import Mock

from vllm.v1.core.sched.output import SchedulerOutput
from vllm_dual.scheduler import DualScheduler


def test_blocked_waiting_prompt_cannot_starve_pending_large():
    scheduler = DualScheduler.__new__(DualScheduler)
    scheduler.dual_model_config = SimpleNamespace(
        enabled=True, sync_forward_enabled=True, queue_large=True,
        mode="lazy", large_prefix_cache=False, margin_v4=True,
        queued_flush_positions=None, queued_wait_rounds=None,
    )
    scheduler.requests = {"a": Mock(), "b": Mock()}
    scheduler.running = [scheduler.requests["a"]]
    scheduler.waiting = [scheduler.requests["b"]]
    scheduler.max_num_running_reqs = 128
    scheduler.max_num_scheduled_tokens = 512
    scheduler.large_kv_cache_manager = Mock(num_kv_cache_groups=1)
    scheduler.large_num_computed_tokens = {}
    scheduler.large_batch_gate = Mock()
    scheduler.dual_cleanup_count = 0
    scheduler.small_round = 14
    scheduler.pending_large = {("a", 13): (189, 14)}
    scheduler.draining_large = False

    # The small scheduler cannot admit b and a already has its small KV.
    empty = SchedulerOutput.make_empty()
    empty.finished_req_ids = {"done"}
    scheduler._schedule_with_large_batch_gate = Mock(return_value=empty)
    assert scheduler.schedule() is empty
    assert empty.finished_req_ids == {"done"}
    assert scheduler.dual_cleanup_count == 1

    # No small token was produced to age the pending entry.
    flush = scheduler.schedule()
    assert flush.dual_flush == [("a", 13)]
    assert flush.num_scheduled_tokens == {"a": 1}
    assert scheduler.small_round == 14
    assert not scheduler.draining_large
    scheduler._schedule_with_large_batch_gate.assert_called_once()


def test_queued_threshold_and_timeout_are_independent_of_concurrency():
    scheduler = DualScheduler.__new__(DualScheduler)
    cfg = SimpleNamespace(
        enabled=False, queue_large=True, large_prefix_cache=False, margin_v4=False,
        queued_flush_positions=128, queued_wait_rounds=3,
    )
    scheduler.dual_model_config = cfg
    scheduler.requests = {"a": Mock(), "b": Mock()}
    scheduler.running = list(scheduler.requests.values())
    scheduler.waiting = []
    scheduler.max_num_running_reqs = 32
    scheduler.max_num_scheduled_tokens = 512
    scheduler.large_kv_cache_manager = Mock(num_kv_cache_groups=1)
    scheduler.pending_large = {("a", 0): (70, 7)}
    scheduler.small_round = 9
    scheduler.draining_large = False
    small = SimpleNamespace(total_num_scheduled_tokens=1)
    scheduler._schedule_with_large_batch_gate = Mock(return_value=small)
    assert scheduler.schedule() is small
    scheduler.small_round = 10
    assert scheduler.schedule().dual_flush == [("a", 0)]
    scheduler.small_round = 7
    cfg.queued_flush_positions = 70
    assert scheduler.schedule().dual_flush == [("a", 0)]
    cfg.queued_flush_positions = None
    assert scheduler.schedule().dual_flush == [("a", 0)]
    cfg.queued_flush_positions = 128
    scheduler.running.pop()
    assert scheduler.schedule().dual_flush == [("a", 0)]


def test_queue_options_validate_and_round_trip():
    from vllm_dual.config import DualModelConfig

    args = dict(enabled=True, mode="lazy", sync_forward_enabled=True,
                router_type="entropy", queue_large=True)
    config = DualModelConfig(**args, queued_wait_rounds=2, queued_flush_positions=96)
    assert DualModelConfig.from_additional_config({"dual_model": config.to_dict()}) == config
    for option in ("queued_wait_rounds", "queued_flush_positions"):
        for value in (0, -1, True, 1.5):
            try:
                DualModelConfig(**args, **{option: value})
            except ValueError as exc:
                assert option in str(exc)
            else:
                raise AssertionError(f"accepted {option}={value}")


def test_flushed_history_is_counted_once_across_private_page_boundaries():
    from unittest.mock import patch

    from vllm.v1.core.sched.scheduler import Scheduler

    s = DualScheduler.__new__(DualScheduler)
    s.dual_model_config = SimpleNamespace(
        enabled=True, sync_forward_enabled=True, queue_large=True,
        mode="lazy", large_prefix_cache=False, routes_in_worker=True,
    )
    s.pending_large = {("a", 0): (16, 0)}
    req = SimpleNamespace(request_id="a", num_tokens=16, num_output_tokens=0)
    s.requests = {"a": req}
    s.large_num_computed_tokens = {}
    s._private_pages = {"a": ([7],)}
    s._incremental_blocks = True
    s.block_size = 16
    s.small_total_blocks = s.large_total_blocks = 5
    s.small_initial_free_blocks = s.large_initial_free_blocks = 4
    s.large_batch_gate = Mock()
    s.kv_cache_manager = Mock()
    s.large_kv_cache_manager = Mock(num_kv_cache_groups=1)
    for m in (s.kv_cache_manager, s.large_kv_cache_manager):
        m.block_pool.get_num_free_blocks.return_value = 2
    allocate = s.large_kv_cache_manager.allocate_slots
    allocate.return_value.get_block_ids.return_value = ([8],)
    flush = SchedulerOutput.make_empty()
    flush.dual_flush = [("a", 0)]
    with patch.object(Scheduler, "update_from_output"):
        s.update_from_output(flush, Mock())
    assert not s.pending_large
    # The worker owns catch-up progress in queued mode. The scheduler
    # reserves through the public history boundary from position zero.
    assert not s.large_num_computed_tokens

    small = SchedulerOutput.make_empty()
    small.num_scheduled_tokens = {"a": 1}
    small.total_num_scheduled_tokens = 1
    s._schedule_with_large_batch_gate = Mock(return_value=small)
    req.num_output_tokens = 1
    req.all_token_ids = range(17)
    step = s.schedule().dual_model_metadata["a"]
    view, history = allocate.call_args.args
    assert (view.num_computed_tokens, history) == (0, 17)
    assert step.large_block_ids == ([7, 8],)
    assert step.large_delta == 0
    req.all_token_ids = range(32)
    assert s.schedule().dual_model_metadata["a"].large_block_ids == ([7, 8],)
    allocate.assert_called_once()

    s.pending_large = {("a", 1): (16, 2)}
    with patch.object(Scheduler, "_preempt_request"):
        s._preempt_request(req, 0)
    assert not s._private_pages and not s.pending_large
    assert not s.large_num_computed_tokens
    s.large_kv_cache_manager.free.assert_called_once_with(req)


def test_cancelled_route_does_not_restore_private_progress():
    s = DualScheduler.__new__(DualScheduler)
    s.dual_model_config = SimpleNamespace(enabled=False, queue_large=True)
    s.pending_large = {("cancelled", 0): (5, 1)}
    s.requests = {}
    s.large_num_computed_tokens = {}
    s._schedule_with_large_batch_gate = Mock(return_value=SchedulerOutput.make_empty())
    s.schedule()
    assert not s.pending_large and not s.large_num_computed_tokens
