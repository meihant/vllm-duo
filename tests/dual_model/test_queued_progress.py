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
