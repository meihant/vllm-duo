from vllm_dual.batch_gate import LargeBatchGate


def test_small_requests_run_while_large_requests_accumulate() -> None:
    gate = LargeBatchGate(min_batch_size=3, max_wait_steps=4)
    assert gate.select(["l0", "s0", "s1"], {"l0"}) == {"s0", "s1"}
    assert gate.select(["l0", "l1", "s1"], {"l0", "l1"}) == {"s1"}
    assert gate.select(["l0", "l1", "l2"], {"l0", "l1", "l2"}) == {
        "l0",
        "l1",
        "l2",
    }


def test_wait_limit_flushes_partial_large_batch() -> None:
    gate = LargeBatchGate(min_batch_size=4, max_wait_steps=2)
    assert gate.select(["l0", "s0"], {"l0"}) == {"s0"}
    assert gate.select(["l0", "s0"], {"l0"}) == {"l0"}


def test_all_large_flushes_immediately_to_avoid_stall() -> None:
    gate = LargeBatchGate(min_batch_size=8, max_wait_steps=8)
    assert gate.select(["l0", "l1"], {"l0", "l1"}) == {"l0", "l1"}


def test_discard_removes_finished_waiters() -> None:
    gate = LargeBatchGate(min_batch_size=4, max_wait_steps=4)
    gate.select(["l0", "s0"], {"l0"})
    gate.discard({"l0"})
    assert gate.wait_steps == {}


def test_grpo_flush_splits_by_private_positions_and_returns_one_public_sample():
    from types import SimpleNamespace

    from vllm_dual.scheduler import DualScheduler

    pending = {("a", 3): (130, 1), ("b", 4): (100, 1), ("c", 2): (50, 2)}
    scheduler = SimpleNamespace(
        dual_model_config=SimpleNamespace(large_prefix_cache=False),
        pending_large=pending.copy(),
        max_num_scheduled_tokens=256,
        large_kv_cache_manager=SimpleNamespace(num_kv_cache_groups=1),
    )
    first = DualScheduler._schedule_large_flush(scheduler)
    assert first.dual_flush == [("a", 3), ("b", 4)]
    assert first.num_scheduled_tokens == {"a": 1, "b": 1}
    assert first.total_num_scheduled_tokens == 2
    assert first.num_common_prefix_blocks == [0]
    assert scheduler.draining_large
    assert scheduler.pending_large == pending
    for key in first.dual_flush:
        del scheduler.pending_large[key]
    second = DualScheduler._schedule_large_flush(scheduler)
    assert second.dual_flush == [("c", 2)]
    assert not scheduler.draining_large


def test_private_prefix_hit_attaches_only_on_first_large_flush():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_dual.scheduler import DualScheduler

    manager = Mock(num_kv_cache_groups=1)
    manager.get_computed_blocks.return_value = (["six cached blocks"], 96)
    manager.get_blocks.return_value.get_block_ids.return_value = ([1, 2, 3, 4, 5, 6, 7, 8, 9],)
    first = SimpleNamespace(num_tokens=131, num_prompt_tokens=128)
    later = SimpleNamespace(num_tokens=137, num_prompt_tokens=128)
    scheduler = SimpleNamespace(
        dual_model_config=SimpleNamespace(large_prefix_cache=True),
        pending_large={("first", 3): (131, 1), ("later", 9): (4, 1)},
        requests={"first": first, "later": later},
        max_num_scheduled_tokens=256,
        large_kv_cache_manager=manager,
    )
    out = DualScheduler._schedule_large_flush(scheduler)
    manager.get_computed_blocks.assert_called_once_with(first)
    assert out.dual_cache_pages["first"][:2] == (0, 96)
    assert out.dual_cache_pages["later"][:2] == (133, 0)
    a, b = manager.allocate_slots.call_args_list
    assert (a.args[0].num_computed_tokens, a.args[1]) == (0, 35)
    assert (b.args[0].num_computed_tokens, b.args[1]) == (133, 4)
    assert a.kwargs["delay_cache_blocks"] and b.kwargs["delay_cache_blocks"]
    manager.cache_blocks.assert_not_called()
