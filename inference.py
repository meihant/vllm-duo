"""Generate a reply with Qwen3-0.6B and Qwen3-32B on one GPU."""

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

ROUTERS = {"citer": "citer", "canary": "canary_native_three_margin"}
THRESHOLDS = {"citer": 0.915, "canary": 0.45}


def parse_args(work, argv=None):
    pub = work / "canary_pub"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", choices=ROUTERS, default="citer")
    parser.add_argument("--prompt", default="What is the capital of France?")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--small-model", default=str(work / "models/Qwen3-0.6B"))
    parser.add_argument("--large-model", default=str(work / "models/Qwen3-32B"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument(
        "--save-config", type=Path, help="Save engine options for serving"
    )
    # Use the published Canary decoding helpers with the v1.4 queue defaults.
    parser.set_defaults(
        context_window=32768,
        max_num_batched_tokens=32768,
        max_num_seqs=16,
        max_cudagraph_capture_size=1024,
        queued_flush_positions=256,
        queued_wait_rounds=4,
        kv_cache_memory_bytes=None,
        eager=False,
        duo_switches=(),
        incremental_penalty=True,
        reuse_penalty_buffer=False,
    )
    a = parser.parse_args(argv)
    a.router_source = pub / "tools/vllm_duo" if a.router == "canary" else None
    if a.checkpoint is None:
        if a.router == "canary":
            a.checkpoint = pub / "checkpoints/native_margin_three_0.6_32B.pt"
        else:
            a.checkpoint = (
                work / "baseline_assets/gsm8k_06b_32b/citer/confidence_model.pth"
            )
    if a.threshold is None:
        a.threshold = THRESHOLDS[a.router]
    if not 0 <= a.threshold <= 1 or a.max_tokens < 1:
        parser.error("Expected a threshold in [0, 1] and a positive token limit")
    if not a.checkpoint.is_file() or not (pub / "tools/canary/decoding.py").is_file():
        parser.error("Missing router assets. Run bash download.sh first.")
    return a


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    work = Path(os.getenv("CANARY_WORK", ".")).resolve()
    a = parse_args(work)
    sys.path.insert(0, str(work / "canary_pub"))
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from tools.canary import decoding
    from tools.canary.kv_budget import resolve_budget
    from vllm import LLM
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    resolve_budget(a)
    options = decoding.engine_options(a, a.small_model, router_type=ROUTERS[a.router])
    if a.save_config:
        # The server accepts --disable-log-stats as a one-way switch.
        save(a.save_config, dict(options, disable_log_stats=True))
    llm = LLM(**deepcopy(options))
    try:
        generate(llm, a, decoding)
    finally:
        llm.llm_engine.engine_core.shutdown()
        cleanup_dist_env_and_memory()


def generate(llm, a, decoding):
    worker = decoding.worker_for(llm, dual=True)
    decoding.install_penalties(
        worker, a, decoding.generated_penalty, dual=True, use_native=True
    )
    counts = decoding.count_routes(worker.grpo_router)
    inputs = decoding.prepare(
        [{"id": 0, "problem": a.prompt}],
        llm.get_tokenizer(),
        a.max_tokens,
        context_window=a.context_window,
    )
    start = time.perf_counter()
    output = llm.generate(*inputs, use_tqdm=False)[0].outputs[0]
    elapsed = time.perf_counter() - start
    result = dict(
        router=a.router,
        threshold=a.threshold,
        text=output.text,
        token_ids=list(output.token_ids),
        generated_tokens=len(output.token_ids),
        large_tokens=sum(counts.values()),
        seconds=elapsed,
        tokens_per_second=len(output.token_ids) / elapsed,
    )
    if a.output_json:
        save(a.output_json, result)
    print(output.text)
    print(
        f"{a.router} | {len(output.token_ids)} tokens | "
        f"{result['tokens_per_second']:.2f} tokens/s"
    )


if __name__ == "__main__":
    main()
