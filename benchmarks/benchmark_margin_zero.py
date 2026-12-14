"""One fresh-engine observation in the rotated GSM8K zero-large experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm_dual.config import DualModelConfig


def storage_bytes(runner):
    stores = {kv.untyped_storage().data_ptr(): kv.untyped_storage().nbytes() for kv in runner.kv_caches}
    return sum(stores.values())


def run(group, out, diagnostic=None):
    real = group in ("E-real", "G")
    c = real or group in ("probe", "C", "D", "E", "F")
    models = Path("/root/autodl-tmp/models")
    dataset = ROOT / "artifacts/margin-zero/questions.json"
    questions = json.loads(dataset.read_text())
    assert len(questions) == 512
    pools = out / "pools.json"
    small, large = (models / name for name in ("Qwen3-0.6B", "Qwen3-8B"))
    flags = {}
    if c:
        def page_bytes(path):
            m = json.loads((path/"config.json").read_text())
            return 16 * m["num_hidden_layers"] * 2 * m["num_key_value_heads"] * m["head_dim"] * 2
        s, l = page_bytes(small), page_bytes(large)
        blocks = (56 << 30) // (s+l)
        cfg = DualModelConfig(enabled=True, mode="lazy", sync_forward_enabled=True, queue_large=True,
                              margin_delta=0.2, force_margin_small=not real,
                              merge_margin_readback=group == "G", large_model=str(large),
                              small_kv_cache_bytes=s*blocks, large_kv_cache_bytes=l*blocks, trace_path=None)
        flags.update(worker_cls="vllm_dual.worker.DualWorker", scheduler_cls="vllm_dual.scheduler.DualScheduler",
                     additional_config={"dual_model": cfg.to_dict()})
        budget = (s+l)*blocks
    else:
        budget = (56 << 30) if group == "A" else json.loads(pools.read_text())["small_bytes"]
    llm = LLM(model=str(small), dtype="half", seed=17, block_size=16, max_num_seqs=512,
              max_model_len=8192, max_num_batched_tokens=8192, enable_chunked_prefill=False,
              enable_prefix_caching=False, async_scheduling=False, generation_config="vllm",
              kv_cache_memory_bytes=budget, **flags)
    core = llm.llm_engine.engine_core.engine_core
    worker = core.model_executor.driver_worker.worker
    if group == "D":
        # Replace only the route decision. Sampling still consumes the original
        # logits, including the normal repetition penalty and greedy selection.
        def known_small_actions(logits):
            return [0] * logits.shape[0]
        worker.grpo_router.decide = known_small_actions
    if group in ("E", "E-real"):
        from vllm_dual.fused_margin import fused_actions
        worker.grpo_router.decide = lambda logits: fused_actions(logits, worker.grpo_router.delta)
    if group == "F":
        from vllm_dual.fused_margin import fused_device_actions
        assert worker.dual_model_config.force_margin_small
        # The worker uses only len(actions) to build its forced-small list.
        # The real actions stay on the GPU and sampling proceeds normally.
        worker.grpo_router.decide = lambda logits: fused_device_actions(logits, worker.grpo_router.delta)
    scheduler = core.scheduler
    sizes = dict(small_bytes=storage_bytes(worker.model_runner),
                 large_bytes=storage_bytes(worker.large_model_runner) if c else 0)
    if c:
        assert sizes == dict(small_bytes=cfg.small_kv_cache_bytes, large_bytes=cfg.large_kv_cache_bytes)
    else:
        assert sizes["small_bytes"] == budget
    ids = [llm.get_tokenizer().apply_chat_template([{"role":"user","content":q}], tokenize=True,
           add_generation_prompt=True, enable_thinking=False) for q in questions]
    prompts = [{"prompt_token_ids":i} for i in ids]
    def params(max_tokens):
        return SamplingParams(temperature=0, repetition_penalty=1.15, max_tokens=max_tokens,
                              stop_token_ids=[151643,151645], ignore_eos=False)
    stats = dict(recompute_positions=0, preemptions=0, resumptions=0, large_positions=0, large_forwards=0, peak_active=0)
    execute = GPUModelRunner.execute_model
    schedule = scheduler.schedule
    def observe_forward(runner, sched, *args, **kwargs):
        if c and runner is worker.large_model_runner and sched.total_num_scheduled_tokens:
            stats["large_forwards"] += 1
            stats["large_positions"] += sched.total_num_scheduled_tokens
        return execute(runner, sched, *args, **kwargs)
    def observe_schedule():
        result = schedule()
        stats["peak_active"] = max(stats["peak_active"],len(scheduler.running))
        stats["preemptions"] += len(result.preempted_req_ids or ())
        for rid in result.scheduled_cached_reqs.resumed_req_ids:
            # APC and chunked prefill disabled. Last query is the new decode
            # position. All earlier queries replay previously computed KV.
            count = result.num_scheduled_tokens[rid]
            assert count == scheduler.requests[rid].num_tokens
            stats["recompute_positions"] += count - 1
            stats["resumptions"] += 1
        return result
    warm = params(32)
    if group == "probe":
        router = worker.grpo_router
        decide = router.decide
        raw = []
        def audit(logits):
            actions = decide(logits)
            raw.extend(actions)
            return actions
        with patch.object(router,"decide",audit), patch.object(GPUModelRunner,"execute_model",observe_forward):
            outputs = llm.generate(prompts,warm,use_tqdm=False)
        assert sum(raw)>0 and router.committed == [sum(len(o.outputs[0].token_ids) for o in outputs),0]
        assert len(raw)==sum(router.committed) and stats["large_positions"]==0
        pools.write_text(json.dumps(dict(**sizes,raw_large=sum(raw),decisions=len(raw)))+"\n")
        return
    audit = {}
    if real and diagnostic == "readback":
        from margin_readback_audit import audit_warmup
        audit = audit_warmup(worker, lambda: llm.generate(prompts, warm, use_tqdm=False), group == "G")
    else:
        llm.generate(prompts,warm,use_tqdm=False)
    if group == "G":
        worker.merged_readbacks = 0
    assert not scheduler.requests
    if c:
        assert sizes["small_bytes"] == json.loads(pools.read_text())["small_bytes"]
        worker.grpo_router.committed[:] = [0,0]
    monitor = None
    if diagnostic == "replay":
        from margin_diagnostics import Replay
        from copy import copy
        monitor = Replay(copy(worker.grpo_router), out)
    elif diagnostic == "events":
        from margin_diagnostics import EventProfile
        monitor = EventProfile(group, worker.grpo_router.delta, 8192 + 512)
    if monitor is not None:
        worker.grpo_router.decide = monitor
    sampling = params(None)
    with patch.object(scheduler,"schedule",observe_schedule), patch.object(GPUModelRunner,"execute_model",observe_forward):
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = llm.generate(prompts,sampling,use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
    tokens = [list(o.outputs[0].token_ids) for o in outputs]
    assert len(outputs)==512 and all(list(o.prompt_token_ids)==i for o,i in zip(outputs,ids))
    assert all(len(t)>0 and len(t)+len(i)<=8192 for i,t in zip(ids,tokens))
    total = sum(map(len,tokens))
    if real:
        assert sum(worker.grpo_router.committed) == total
        assert 0 < worker.grpo_router.committed[1] <= stats["large_positions"]
        assert stats["large_forwards"] > 0
    elif c:
        assert worker.grpo_router.committed == [total,0] and stats["large_positions"]==0
    assert stats["preemptions"]==stats["resumptions"]
    details = monitor.summary() if monitor else audit
    if group == "G":
        details["merged_readbacks"] = worker.merged_readbacks
    if diagnostic == "replay":
        assert details["rows"] == total and details["flips"] == 0 and details["max_abs"] < 1e-5, details
    return dict(group=group, diagnostic=diagnostic, details=details,commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                **sizes, **stats, seconds=elapsed, tokens=total,tok_s=total/elapsed,
                large_commits=worker.grpo_router.committed[1] if c else 0,
                lengths=[len(t) for t in tokens], token_digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=["probe","A","B","C","D","E","F","E-real","G"])
    parser.add_argument("label")
    parser.add_argument("--diagnostic", choices=["replay","events","readback"])
    args=parser.parse_args()
    if args.diagnostic and args.group not in {"replay":["C"], "events":["C","E","F"], "readback":["E-real","G"]}[args.diagnostic]:
        parser.error("replay requires C; event profiling requires C or E")
    out=Path("results")
    out.mkdir(exist_ok=True)
    result=run(args.group,out,args.diagnostic)
    if result:
        (out/(args.label+".json")).write_text(json.dumps(result,indent=2)+"\n")
        print(args.label,result["tok_s"],flush=True)
