import torch
from .trace import SUMMARIES
from comb_jellies.r2r_disagreement_head import load

class NativeMargin:
    def __init__(self, runner, config):
        self.runner = runner
        self.threshold = config.router_large_threshold
        self.head, _ = load(config.router_checkpoint, runner.device)
        print("Loaded native margin", self.head.config, self.threshold, flush=True)

    def decide(self, logits):
        state = self.runner.execute_model_state
        embed = self.runner.model.embed_input_ids(logits.argmax(-1))
        x = torch.cat([state.sample_hidden_states, logits.topk(100).values, embed], dim=-1).half()
        return self.head(x).sigmoid() >= self.threshold

    def commit(self, rid, index, action):
        s = SUMMARIES.setdefault(rid, dict(large_tokens=0, large_history_tokens=0, tokens=0))
        s['tokens'] += 1
        if action:
            s['large_tokens'] += 1
            s['large_history_tokens'] = len(self.runner.requests[rid].prompt_token_ids) + s['tokens'] - 1

    def discard(self, rid):
        pass
