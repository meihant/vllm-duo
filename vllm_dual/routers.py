"""Adapters for checkpoint routers; model execution stays in DualWorker."""

import importlib.util
import sys
from pathlib import Path

import torch


def load_source(source, relative_path, module_name):
    path = Path(source).expanduser().resolve() / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Router source file not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CanaryMarginRouter:
    """Canary native_three_margin: hidden state, top logits, candidate embedding."""

    def __init__(self, config, hidden_size, device, runner):
        source = load_source(
            config.router_source,
            "hf_eval/code/all_states/comb_jellies/r2r_disagreement_head.py",
            "_vllm_dual_canary_head",
        )
        self.head, _ = source.load(config.router_checkpoint, device)
        if self.head.config["hidden_dim"] != hidden_size or self.head.include_entropy:
            raise ValueError("Expected a native three-feature checkpoint matching the small model")
        self.runner = runner
        self.threshold = config.router_large_threshold

    @torch.inference_mode()
    def decide_device(self, req_ids, hidden):
        logits = self.runner.execute_model_state.logits
        if len(req_ids) != hidden.shape[0] or len(req_ids) != logits.shape[0]:
            raise ValueError("Expected one hidden state and logits row per request")
        candidate = logits.argmax(dim=-1)
        embedding = self.runner.model.embed_input_ids(candidate)
        features = torch.cat((
            hidden,
            logits.topk(self.head.config["top_k"], sorted=True).values,
            embedding,
        ), dim=-1).half()
        return (self.head(features).sigmoid() >= self.threshold).long()

    def decide(self, req_ids, hidden):
        return self.decide_device(req_ids, hidden).tolist()

    def commit(self, req_id, output_index, route):
        pass

    def discard(self, req_id):
        pass


def load_router(config, model_config, device, runner):
    if config.router_type == "grpo":
        from .grpo_router import GrpoRouter

        return GrpoRouter(
            config.router_checkpoint, model_config.model,
            model_config.hf_config.hidden_size, device,
            large_threshold=config.router_large_threshold,
        )
    if config.router_type == "canary_native_three_margin":
        return CanaryMarginRouter(config, model_config.hf_config.hidden_size, device, runner)
    if config.router_type == "comb_jellies":
        # The published adapter imports its HF policy from the repository root.
        sys.path.insert(0, str(Path(config.router_source).expanduser().resolve()))
        try:
            source = load_source(config.router_source, "vllm_span_router.py", "_vllm_dual_span_router")
        finally:
            sys.path.pop(0)
        return source.SpanRouter(
            config.router_checkpoint, model_config.hf_config.hidden_size,
            device, runner.requests,
        )
    raise ValueError(f"Unsupported router_type: {config.router_type}")
