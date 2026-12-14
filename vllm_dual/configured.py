"""Shared configuration for local inference and the OpenAI-compatible server."""

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from .config import DualModelConfig


def load_config(path):
    # Paths use the working directory, exactly as native vLLM arguments do.
    values = json.loads(Path(path).read_text())
    additional = values.get("additional_config")
    dual = DualModelConfig.from_additional_config(additional)
    if dual.enabled and not (
        {"small_kv_cache_bytes", "large_kv_cache_bytes", "auto_split_kv_cache"}
        & additional["dual_model"].keys()
    ):
        # An explicit per-runner budget always keeps the manual split.
        dual = replace(dual, auto_split_kv_cache=True)
    if not dual.enabled or not dual.routes_in_worker:
        raise ValueError("Configuration must enable dual_model and select a router")
    if not values.get("model"):
        raise ValueError("Configuration must specify the small model in 'model'")
    defaults = dict(
        worker_cls="vllm_dual.worker.DualWorker",
        scheduler_cls="vllm_dual.scheduler.DualScheduler",
        dtype="half",
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        block_size=16,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        async_scheduling=False,
        seed=17,
        generation_config="vllm",
        kv_cache_memory_bytes=dual.small_kv_cache_bytes + dual.large_kv_cache_bytes,
    )
    defaults.update(values)
    defaults["additional_config"] = {
        **values["additional_config"],
        "dual_model": dual.to_dict(),
    }
    return defaults


def server_command(config, host, port):
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        "vllm-duo",
    ]
    for key, value in config.items():
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            command.append(f"--{'' if value else 'no-'}{flag}")
        elif value is not None:
            command.extend(
                [
                    f"--{flag}",
                    json.dumps(value)
                    if isinstance(value, (dict, list))
                    else str(value),
                ]
            )
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "serve"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = load_config(args.config)
    os.environ.setdefault("VLLM_USE_V1", "1")
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.command == "serve":
        os.execv(sys.executable, server_command(config, args.host, args.port))
    from vllm import LLM, SamplingParams

    llm = LLM(**config)
    start = time.perf_counter()
    outputs = llm.generate(
        [args.prompt], SamplingParams(temperature=0, max_tokens=args.max_tokens)
    )
    elapsed = time.perf_counter() - start
    output = outputs[0].outputs[0]
    result = dict(
        text=output.text,
        token_ids=list(output.token_ids),
        generated_tokens=len(output.token_ids),
        seconds=elapsed,
        tokens_per_second=len(output.token_ids) / elapsed,
    )
    content = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(content + "\n")
    print(content)
