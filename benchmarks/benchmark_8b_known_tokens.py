"""CUDA-event timing of teacher-forced 8B catch-up with an identical 128-token KV."""
import argparse
import json
import os
import statistics
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")

import torch
from vllm import LLM, SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput


@torch.inference_mode()
def run(model):
    batch, prefix, suffix, block = 16, 128, 8, 16
    llm = LLM(model=str(model), dtype="half", seed=17, max_model_len=160,
              max_num_seqs=batch, max_num_batched_tokens=2048, block_size=block,
              kv_cache_memory_bytes=1 << 30, enable_chunked_prefill=False,
              enable_prefix_caching=False, async_scheduling=False, generation_config="vllm")
    runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    params = SamplingParams(temperature=0, max_tokens=1)
    rows = {str(i): [1000 + (37*i+j) % 1000 for j in range(prefix+suffix)] for i in range(batch)}
    ids = list(rows)
    # One KV cache group. Block zero is reserved. Every request has eight
    # prompt pages and its own ninth page for both suffix schedules.
    pages = 9
    init = SchedulerOutput.make_empty()
    init.num_common_prefix_blocks = [0]
    init.scheduled_new_reqs = [
        NewRequestData(rid, tokens, [], params, None,
                       (list(range(1+i*pages, 1+(i+1)*pages)),), 0, None)
        for i, (rid, tokens) in enumerate(rows.items())
    ]
    init.num_scheduled_tokens = dict.fromkeys(ids, prefix)
    init.total_num_scheduled_tokens = batch * prefix

    def make_steps(width):
        steps = []
        for offset in range(0, suffix, width):
            step = SchedulerOutput.make_empty()
            step.num_common_prefix_blocks = [0]
            step.scheduled_cached_reqs = CachedRequestData(
                req_ids=ids, resumed_req_ids=set(), new_token_ids=[], all_token_ids={},
                new_block_ids=[None]*batch, num_computed_tokens=[prefix+offset]*batch,
                num_output_tokens=[0]*batch)
            step.num_scheduled_tokens = dict.fromkeys(ids, width)
            step.total_num_scheduled_tokens = batch * width
            steps.append(step)
        return steps

    schedules = {width: make_steps(width) for width in (1, 8)}
    original_projection = runner.model.compute_logits
    times = {1: [], 8: []}
    references = {}

    for repeat in range(-1, 9):
        for width in ((1, 8) if repeat % 2 == 0 else (8, 1)):
            # Clear all physical KV and replay identical prefix into identical
            # pages. Prefix construction, reset, and audit reads are untimed.
            init.finished_req_ids = set(runner.requests)
            for kv in runner.kv_caches:
                kv.zero_()
            with patch.object(runner.model, "compute_logits", lambda hidden: None):
                runner.execute_model(init)
            runner.execute_model_state = None
            project_last = False
            projections = 0

            def final_logits(hidden):
                nonlocal projections
                if project_last:
                    projections += 1
                    assert hidden.shape[0] == batch
                    return original_projection(hidden)
                return None

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with patch.object(runner.model, "compute_logits", final_logits):
                torch.cuda.synchronize()
                start.record()
                for i, step in enumerate(schedules[width]):
                    project_last = i == len(schedules[width]) - 1
                    runner.execute_model(step)
                    state = runner.execute_model_state
                    runner.execute_model_state = None
                    if repeat == -1:
                        offset = prefix + i*width
                        expected = [tok for rid in runner.input_batch.req_ids
                                    for tok in rows[rid][offset:offset+width]]
                        assert runner.input_ids.gpu[:batch*width].tolist() == expected
                end.record()
                end.synchronize()
            assert projections == 1
            if repeat >= 0:
                times[width].append(start.elapsed_time(end))
            else:
                order = [runner.input_batch.req_id_to_index[rid] for rid in ids]
                references[width] = state.logits[order].float().cpu()
    a, b = references[1], references[8]
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    agreement = (a.argmax(1) == b.argmax(1)).sum().item()
    diff = (a-b).abs()
    cosine = torch.nn.functional.cosine_similarity(a, b).min().item()
    assert cosine > 0.999, cosine
    medians = {w: statistics.median(samples) for w, samples in times.items()}
    return dict(model=str(model), batch=batch, prefix=prefix, suffix=suffix,
                positions=batch*suffix, forward_calls={1: 8, 8: 1}, ms=times,
                median_ms=medians, speedup=medians[1]/medians[8],
                final_argmax_agree=agreement, final_max_abs=diff.max().item(),
                final_mean_abs=diff.mean().item(), final_min_cosine=cosine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.model)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
