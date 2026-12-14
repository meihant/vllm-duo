"""Untimed checks on the first routed batch and first actual 8B commit."""
from contextlib import ExitStack
import hashlib
import json
from unittest.mock import patch

import torch


def audit_warmup(worker, generate, merged):
    runner = worker.model_runner
    route = worker.grpo_router.decide
    sample = worker._sample_or_defer
    flush = worker._flush_large
    report = {}

    def profile_first_route(logits):
        if "route_d2h_events" in report:
            return route(logits)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            actions = route(logits)
        copies = [e.name for e in profile.events() if "dtoh" in e.name.lower()]
        assert (len(copies) == 0) == merged, copies
        assert isinstance(actions, torch.Tensor) == merged
        report["route_d2h_events"] = copies
        return actions

    def sample_checked(grammar):
        if "request_id" in report:
            return sample(grammar)
        batch = runner.input_batch
        before = {rid: (list(runner.requests[rid].output_token_ids),
                        int(batch.num_tokens_no_spec[batch.req_id_to_index[rid]]),
                        worker.dual_request_states[rid].small_num_computed_tokens)
                  for rid in worker.pending_dual_steps}
        output = sample(grammar)
        if output.dual_deferred:
            (rid, index), _ = output.dual_deferred[0]
            row = batch.req_id_to_index[rid]
            history, dense_len, small_before = before[rid]
            plan, _, _ = worker.pending_large[rid, index]
            state = worker.dual_request_states[rid]
            assert output.sampled_token_ids[row] == []
            assert runner.requests[rid].output_token_ids == history
            assert int(batch.num_tokens_no_spec[row]) == dense_len
            assert len(history) == state.output_index == index
            assert small_before < state.small_num_computed_tokens == plan.history_len_before
            report.update(request_id=rid, output_index=index, dense_before=dense_len,
                          small_kv_before=small_before, small_kv_after=state.small_num_computed_tokens,
                          output_before=len(history), output_deferred=len(history), prefix=history)
        return output

    def flush_checked(sched, keys):
        rid = report.get("request_id")
        key = (rid, report.get("output_index"))
        check = key in keys and "private_8b_token" not in report
        if check:
            assert runner.requests[rid].output_token_ids == report["prefix"]
        output = flush(sched, keys)
        if check:
            token, = output.sampled_token_ids[output.req_id_to_index[rid]]
            assert runner.requests[rid].output_token_ids == report.pop("prefix") + [token]
            assert worker.large_model_runner.requests[rid].output_token_ids[-1] == token >= 0
            assert worker.dual_request_states[rid].output_index == key[1] + 1
            assert key not in worker.pending_large
            row = runner.input_batch.req_id_to_index.get(rid)
            if row is not None:
                dense = int(runner.input_batch.num_tokens_no_spec[row])
                assert dense == report["dense_before"] + 1
                assert runner.input_batch.token_ids_cpu[row, dense - 1] == token
            report.update(output_flushed=len(runner.requests[rid].output_token_ids),
                          private_8b_token=token, public_token=runner.requests[rid].output_token_ids[-1])
        return output

    actions_by_request = {}
    commit = worker.grpo_router.commit

    def audit_commit(rid, index, action):
        actions = actions_by_request.setdefault(rid, [])
        assert len(actions) == index
        actions.append(action)
        commit(rid, index, action)

    with ExitStack() as stack:
        stack.enter_context(patch.object(worker.grpo_router, "commit", audit_commit))
        stack.enter_context(patch.object(worker.grpo_router, "decide", profile_first_route))
        stack.enter_context(patch.object(worker, "_sample_or_defer", sample_checked))
        stack.enter_context(patch.object(worker, "_flush_large", flush_checked))
        outputs = generate()
    records = [(actions_by_request[o.request_id], list(o.outputs[0].token_ids)) for o in outputs]
    assert all(len(actions) == len(tokens) for actions, tokens in records)
    report["warmup_actions_tokens_sha256"] = hashlib.sha256(json.dumps(records).encode()).hexdigest()
    assert "private_8b_token" in report, report
    return report
