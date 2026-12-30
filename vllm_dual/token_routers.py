"""Token policies evaluated on the resident vLLM small model's forward pass."""

import hashlib
import math

import torch
from torch import nn


class TokenRouter:
    """Token policies share the worker's queued and immediate interfaces."""

    def __init__(self, config, runner):
        self.threshold = config.router_large_threshold
        self.runner = runner

    @torch.inference_mode()
    def decide_device(self, req_ids, hidden):
        logits = self.runner.execute_model_state.logits
        if len(req_ids) != hidden.shape[0] or len(req_ids) != logits.shape[0]:
            raise ValueError("Expected one hidden state and logits row per request")
        return self.select_large(hidden, logits).long()

    def decide(self, req_ids, hidden):
        return self.decide_device(req_ids, hidden).tolist()

    def commit(self, req_id, output_index, route):
        pass

    def discard(self, req_id):
        pass


class EntropyRouter(TokenRouter):
    def select_large(self, hidden, logits):
        # Full-vocabulary Shannon entropy in nats, before sampling penalties.
        logp = logits.float().log_softmax(-1)
        entropy = -(logp.exp() * logp.masked_fill(logp.isneginf(), 0)).sum(-1)
        vocab = logits.shape[-1]
        normalized = entropy / math.log(vocab) if vocab > 1 else entropy
        return normalized >= self.threshold


class ForceSLMRouter(TokenRouter):
    def select_large(self, hidden, logits):
        return logits.new_zeros(len(logits), dtype=torch.long)


class ForceLLMRouter(TokenRouter):
    def select_large(self, hidden, logits):
        return logits.new_ones(len(logits), dtype=torch.long)


class RandomRouter(TokenRouter):
    """Match canary_pub. Start on SLM and draw only after an accepted token."""

    def __init__(self, config, runner):
        super().__init__(config, runner)
        self.probability = self.threshold
        self.seed = config.router_seed
        self.next_large = {}

    def decide(self, req_ids, hidden):
        return [int(self.next_large.get(rid, False)) for rid in req_ids]

    def decide_device(self, req_ids, hidden):
        return torch.tensor(
            self.decide(req_ids, hidden), device=hidden.device, dtype=torch.long
        )

    def commit(self, req_id, output_index, route):
        key = f"{self.seed}:{req_id}:{output_index}".encode()
        draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        self.next_large[req_id] = draw > 1 - self.probability

    def discard(self, req_id):
        self.next_large.pop(req_id, None)


class CoLLMRouter(TokenRouter):
    # The published Qwen3 Co-LLM SLM has one additional control token.
    DEFER = 151669

    @classmethod
    def check_vocab(cls, small, large, small_vocab, large_vocab):
        if (
            small.vocab_size != cls.DEFER + 1
            or large.vocab_size < cls.DEFER
            or small_vocab.get("<|defer|>") != cls.DEFER
            or set(large_vocab.values()) != set(range(cls.DEFER))
            or small_vocab != {**large_vocab, "<|defer|>": cls.DEFER}
        ):
            raise ValueError(
                "Expected the trained Co-LLM Qwen3 SLM and shared text IDs"
            )

    @classmethod
    def mask_text_logits(cls, logits):
        # Both runners sample in place. Keep the full buffer shape for vLLM
        # but exclude the control ID and any padding from sampling and traces.
        logits[..., cls.DEFER :] = -torch.inf
        return logits[..., : cls.DEFER]

    def select_large(self, hidden, logits):
        # vLLM already computed hidden @ lm_head.T. Read before masking.
        return logits[:, self.DEFER].to(hidden.dtype).sigmoid().float() > self.threshold


class ConfidenceHead(nn.Module):
    """Inference layout of the Qwen3 CITER confidence_model.pth state dict."""

    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.BatchNorm1d(2 * width),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(2 * width, width),
        )
        self.linear = nn.Linear(width, 1)

    def forward(self, hidden):
        return self.linear(self.mlp(hidden)).squeeze(-1).sigmoid()


class CiterRouter(TokenRouter):
    def __init__(self, config, runner, width, device):
        super().__init__(config, runner)
        self.head = ConfidenceHead(width)
        weights = torch.load(
            config.router_checkpoint, map_location="cpu", weights_only=True
        )
        self.head.load_state_dict(weights, strict=True)
        self.head.to(device=device, dtype=torch.bfloat16).eval()

    def select_large(self, hidden, logits):
        return self.head(hidden.bfloat16()) < self.threshold


class _Block(nn.Module):
    def __init__(self, width, out, expansion):
        super().__init__()
        self.layer_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * expansion),
            nn.GELU(),
            nn.Identity(),  # Preserve the training checkpoint's dropout slot.
            nn.Linear(width * expansion, out),
        )
        self.dim_change = nn.Identity() if width == out else nn.Linear(width, out)

    def forward(self, x):
        return self.dim_change(x) + self.mlp(self.layer_norm(x))


class R2RHead(nn.Module):
    """Published frozen-embedding HiddenStatesTokenLMHeadLogitsClassifier."""

    def __init__(self, width, args):
        super().__init__()
        if (
            args["hidden_states_size"] != width
            or not args["freeze_lm_head"]
            or args.get("normalize_input")
            or args.get("use_position_embedding")
        ):
            raise ValueError(
                "Expected the frozen Qwen3 R2R head matching the small model"
            )
        dims = args["hidden_dims"]
        self.logits_projection = nn.Linear(args["logits_size"], width)
        self.combined_projection = nn.Linear(3 * width, dims[0])
        self.backbone = nn.Sequential()
        self.backbone.input_projection = nn.Linear(dims[0], dims[0])
        self.backbone.blocks = nn.Sequential(
            *(
                _Block(w, out, args["expansion_factor"])
                for w, out in zip(dims, [*dims[1:], dims[-1]])
            )
        )
        self.backbone.output_layer = nn.Sequential(
            nn.LayerNorm(dims[-1]), nn.Linear(dims[-1], 1)
        )

    def forward(self, hidden, embedding, top):
        features = torch.cat(
            (hidden.float(), embedding.float(), self.logits_projection(top.float())), -1
        )
        return self.backbone(self.combined_projection(features)).squeeze(-1).sigmoid()


class R2RRouter(TokenRouter):
    def __init__(self, config, runner, width, device):
        super().__init__(config, runner)
        data = torch.load(
            config.router_checkpoint, map_location="cpu", weights_only=True
        )
        if data.get("model_type") != "HiddenStatesTokenLMHeadLogitsClassifier":
            raise ValueError("Expected the official R2R default_router.pt checkpoint")
        self.head = R2RHead(width, data["init_args"])
        self.head.load_state_dict(data["state_dict"], strict=True)
        self.head.to(device=device, dtype=torch.float32).eval()

    def select_large(self, hidden, logits):
        embedding = self.runner.model.embed_input_ids(logits.argmax(-1))
        top = logits.topk(self.head.logits_projection.in_features, sorted=True).values
        return self.head(hidden, embedding, top) >= self.threshold
