"""Online probability-margin policy over the current small-model logits."""

import torch


class MarginRouter:
    def __init__(self, delta=0.2, *, fused=False):
        self.fused = fused
        self.delta = delta
        self.committed = [0, 0]

    def decide(self, logits):
        if self.fused:
            from .fused_margin import fused_device_actions

            return fused_device_actions(logits, self.delta)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        top = probs.topk(2, dim=-1).values
        return (top[:, 0] - top[:, 1] < self.delta).long().tolist()

    def commit(self, req_id, output_index, action):
        self.committed[action] += 1

    def discard(self, req_id):
        pass
