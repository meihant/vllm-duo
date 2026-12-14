"""Fixed-input, replenished-batch comparison for the single-GPU GRPO worker."""
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from unittest.mock import patch

import torch
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.core.sched.scheduler import Scheduler
from vllm_dual.config import DualModelConfig
from vllm_dual.trace import JsonlTraceWriter


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def pool_size(path, batch, length):
    cfg = json.loads((path / "config.json").read_text())
    block_bytes = 16 * cfg["num_hidden_layers"] * 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * 2
    return (batch * ((length + 15) // 16) + 2) * block_bytes


def run(args):
    batch = args.batch
    output_tokens = getattr(args, "output_tokens", None) or 32
    check = args.workload == "check"
    cache = getattr(args, "large_prefix_cache", False)
    shared = getattr(args, "shared_prompt_prefix", False)
    if batch < 1 or args.mode not in ("large", "grpo"):
        raise ValueError("Use a positive batch and mode large or grpo")
    if args.mode == "grpo" and not args.checkpoint:
        raise ValueError("GRPO requires --checkpoint")
    if args.mode != "grpo" and (check or args.queue_large):
        raise ValueError("Token alignment and the pending queue require GRPO mode")
    args.out.mkdir(parents=True, exist_ok=False)
    small, large = (args.models / name for name in ("Qwen3-0.6B", "Qwen3-8B"))
    length = (224 if args.workload == "gsm8k" else 128) + output_tokens
    step_budget = max(length, 32 * batch)
    small_bytes = pool_size(small, batch, length)
    large_bytes = pool_size(large, batch, length)
    dual = args.mode == "grpo"
    budget = getattr(args, "kv_budget_gib", None)
    if budget is not None:
        # Give both private pools the same number of logical pages so that
        # public KV pressure can drive recomputation for both runners.
        full_blocks = batch * ((length + 15) // 16) + 2
        combined_bytes = large_bytes + (small_bytes if dual else 0)
        blocks = min(full_blocks, (budget << 30) // (combined_bytes // full_blocks))
        small_bytes = blocks * (small_bytes // full_blocks)
        large_bytes = blocks * (large_bytes // full_blocks)
    trace = args.out / "check.jsonl"
    options = {}
    if dual:
        extra = {"queue_large": True} if args.queue_large else {}
        if args.merge_route_readback:
            extra["merge_route_readback"] = True
        if cache:
            extra["large_prefix_cache"] = True
        cfg = DualModelConfig(enabled=True, large_model=str(large), mode="lazy",
                              sync_forward_enabled=True, router_checkpoint=args.checkpoint,
                              router_large_threshold=args.router_large_threshold,
                              small_kv_cache_bytes=small_bytes, large_kv_cache_bytes=large_bytes,
                              trace_path=str(trace) if check else None, **extra)
        options.update(worker_cls="vllm_dual.worker.DualWorker", scheduler_cls="vllm_dual.scheduler.DualScheduler",
                       additional_config={"dual_model": cfg.to_dict()})
    llm = LLM(model=str(small if dual else large), dtype="half", seed=17, block_size=16,
              max_model_len=length, max_num_seqs=batch, max_num_batched_tokens=step_budget,
              kv_cache_memory_bytes=(small_bytes if dual else 0) + large_bytes,
              enable_chunked_prefill=False, enable_prefix_caching=cache and not dual, async_scheduling=False,
              generation_config="vllm", **options)
    if args.workload == "gsm8k":
        questions = json.loads(args.questions.read_text())[:96]
        assert len(questions) == batch == 96
        ids = [llm.get_tokenizer().apply_chat_template([{"role": "user", "content": q}],
               tokenize=True, add_generation_prompt=True, enable_thinking=False) for q in questions]
    else:
        count = batch if check else 4 * batch
        salt = 1000 + batch * 100
        ids = [[1000 + (salt + row * 37 + j) % 1000 for j in range(128)] for row in range(count)]
        if shared:
            ids = [ids[0][:96] + row[96:] for row in ids]
    assert max(map(len, ids)) + output_tokens <= length
    total_outputs = len(ids) * output_tokens
    prompts = [{"prompt_token_ids": seq} for seq in ids]
    params = SamplingParams(temperature=0.0, max_tokens=output_tokens, ignore_eos=True)
    original_execute = GPUModelRunner.execute_model
    original_schedule = Scheduler.schedule
    stats = {}
    hit_audit = {}
    evicted_requests = set()
    restart_audit = {}

    def observe_forward(runner, scheduler_output, *a, **kw):
        n = scheduler_output.num_scheduled_tokens
        if n and runner.model_config.model == str(large):
            stats["large_calls"] += 1
            stats["large_outputs"] += len(n)
            stats["large_history_tokens"] += scheduler_output.total_num_scheduled_tokens - len(n)
            new = scheduler_output.scheduled_new_reqs
            first = {req.req_id for req in new}
            stats["hit_positions"] += sum(req.num_computed_tokens for req in new)
            for rid, delta in n.items():
                group = "first" if rid in first else ("later_one" if delta == 1 else "later_multi")
                stats[group]["calls"] += 1
                stats[group]["positions"] += delta
        if not dual or runner.model_config.model == str(small):
            stats["peak_decode_rows"] = max(stats["peak_decode_rows"], sum(v == 1 for v in n.values()))
        output = original_execute(runner, scheduler_output, *a, **kw)
        if rep == -1 and budget is not None and dual and evicted_requests and not restart_audit and n and runner.model_config.model == str(large):
            resumed = {req.req_id: req for req in scheduler_output.scheduled_new_reqs if req.req_id in evicted_requests}
            if resumed:
                offset = 0
                for rid in runner.input_batch.req_ids:
                    if rid in resumed:
                        req = resumed[rid]
                        actual = runner.input_ids.gpu[offset:offset+n[rid]].tolist()
                        assert req.num_computed_tokens == 0 and actual == req.prompt_token_ids
                        restart_audit.update(request=rid, replayed_tokens=len(actual), history_sha256=digest(actual))
                        break
                    offset += n[rid]
        if rep == -1 and cache and not hit_audit and n and runner.model_config.model == str(large):
            incoming = {req.req_id: req for req in scheduler_output.scheduled_new_reqs if req.num_computed_tokens}
            offset = 0
            for rid in runner.input_batch.req_ids:
                if rid in incoming:
                    req = incoming[rid]
                    actual = runner.input_ids.gpu[offset:offset+n[rid]].tolist()
                    expected = req.prompt_token_ids[req.num_computed_tokens:]
                    assert actual == expected
                    hit_audit.update(request=rid, hit_len=req.num_computed_tokens,
                                     history=req.prompt_token_ids, actual_gpu_ids=actual)
                    break
                offset += n[rid]
        return output

    def observe_schedule(scheduler):
        out = original_schedule(scheduler)
        if budget is not None:
            if rep == -1 and dual and not restart_audit:
                evicted_requests.update(out.preempted_req_ids or ())
            stats["preemptions"] += len(out.preempted_req_ids or ())
            stats["resumptions"] += len(out.scheduled_cached_reqs.resumed_req_ids)
            # Sample the running population on public steps that have at
            # least one resident request in the last quarter of generation.
            if any(req.num_output_tokens >= 3 * output_tokens // 4 for req in scheduler.running):
                stats["late_rounds"] += 1
                stats["late_resident_sum"] += len(scheduler.running)
        stats["peak_active_decode"] = max(stats["peak_active_decode"],
                                          sum(req.num_output_tokens > 0 for req in scheduler.running))
        return out

    records = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(GPUModelRunner, "execute_model", observe_forward))
        stack.enter_context(patch.object(Scheduler, "schedule", observe_schedule))
        if not check:
            stack.enter_context(patch.object(JsonlTraceWriter, "write", lambda self, row: None))
        for rep in ([0] if check else [-1, 0, 1, 2]):
            stats = dict(large_calls=0, large_outputs=0, large_history_tokens=0,
                         peak_decode_rows=0, peak_active_decode=0, hit_positions=0)
            if budget is not None:
                stats.update(preemptions=0, resumptions=0, late_rounds=0, late_resident_sum=0)
            for group in ("first", "later_one", "later_multi"):
                stats[group] = dict(calls=0, positions=0)
            if cache and rep >= 0:
                scheduler = llm.llm_engine.engine_core.engine_core.scheduler
                assert not scheduler.requests and (not dual or not scheduler.pending_large)
                reset = scheduler.large_kv_cache_manager.reset_prefix_cache if dual else llm.reset_prefix_cache
                if not reset():
                    raise RuntimeError("8B prefix cache reset failed after generation")
            torch.cuda.synchronize()
            start = None if check else time.perf_counter()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = None if check else time.perf_counter() - start
            tokens = [list(o.outputs[0].token_ids) for o in outputs]
            assert len(outputs) == len(ids) and all(len(t) == output_tokens for t in tokens)
            assert all(list(o.prompt_token_ids) == inp for o, inp in zip(outputs, ids))
            if output_tokens > 1:
                assert stats["peak_active_decode"] == stats["peak_decode_rows"] == batch, stats
            record = dict(rep=rep, output_sha256=digest(tokens), **stats)
            if budget is not None:
                assert stats["resumptions"] == stats["preemptions"]
                record["late_mean_resident"] = stats["late_resident_sum"] / max(1, stats["late_rounds"])
            record["large_positions"] = stats["large_history_tokens"] + stats["large_outputs"]
            record["large_route_fraction"] = stats["large_outputs"] / total_outputs
            if not dual and cache:
                hits = Counter(o.num_cached_tokens for o in outputs)
                assert stats["hit_positions"] == sum(length * count for length, count in hits.items())
                assert record["large_positions"] + stats["hit_positions"] == sum(map(len, ids)) + total_outputs - len(ids)
                assert stats["large_outputs"] == total_outputs
                record["requests_by_hit_length"] = dict(sorted(hits.items()))
            if elapsed is not None:
                record.update(seconds=elapsed, tok_s=total_outputs / elapsed)
            print(record, flush=True)
            if rep >= 0:
                records.append(record)
            if check:
                events = defaultdict(list)
                for line in trace.read_text().splitlines():
                    e = json.loads(line)
                    assert e["output_index"] == len(events[e["request_id"]])
                    events[e["request_id"]].append((e["route"], e["accepted_token"]))
                ordered = [events[o.request_id] for o in outputs]
                assert [[t for _, t in row] for row in ordered] == tokens
                (args.out / "actions-tokens.json").write_text(json.dumps(ordered))
    result = dict(batch=batch, workload=args.workload, requests=len(ids), input_sha256=digest(ids),
                  output_tokens=output_tokens, total_output_tokens=total_outputs,
                  large_prefix_cache=cache, shared_prompt_prefix=shared, hit_audit=hit_audit,
                  mode=args.mode, queue_large=args.queue_large, router_large_threshold=args.router_large_threshold,
                  small_kv_bytes=small_bytes if dual else 0, large_kv_bytes=large_bytes,
                  kv_budget_gib=budget,
                  restart_audit=restart_audit,
                  max_model_len=length, public_token_budget=step_budget, runs=records)
    if dual:
        result["variant"] = "v3" if args.merge_route_readback else ("v2" if args.queue_large else "v1")
    if not check:
        result["median_tok_s"] = statistics.median(r["tok_s"] for r in records)
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
