"""Untimed logit replay and separate event-instrumented generation."""
import tempfile
import time

import torch
from vllm_dual.fused_margin import fused_margin, fused_actions


class Replay:
    def __init__(self, router, out):
        self.router = router
        self.out = out
        self.errors, self.distances, self.flips = [], [], []
        self.calls = self.positives = 0
        self.closest = float("inf")

    def __call__(self, logits):
        # Spool and reload each batch losslessly. Keep the closest real row
        # on disk; release each full snapshot before processing the next one.
        with tempfile.TemporaryFile(dir="/dev/shm") as f:
            torch.save(logits.detach().cpu(), f)
            f.seek(0)
            host = torch.load(f, weights_only=True)
        x = host.to(logits.device)
        top = torch.softmax(x, -1, dtype=torch.float32).topk(2, dim=-1).values
        ref = top[:, 0] - top[:, 1]
        alt = fused_margin(x)
        assert torch.isfinite(ref).all() and torch.isfinite(alt).all()
        a = self.router.decide(x)
        b = fused_actions(x, self.router.delta)
        assert a == (ref < self.router.delta).long().tolist()
        assert b == (alt < self.router.delta).long().tolist()
        dist = (ref - self.router.delta).abs().cpu()
        idx = int(dist.argmin())
        if dist[idx].item() < self.closest:
            self.closest = dist[idx].item()
            torch.save(dict(logits=host[idx].clone(), reference=ref[idx].item(), fused=alt[idx].item()),
                       self.out/"closest-logits.pt")
        self.errors.append((ref-alt).abs().cpu())
        self.distances.append(dist)
        self.flips.append(torch.tensor(a) != torch.tensor(b))
        self.calls += 1
        self.positives += sum(a)
        return a

    def summary(self):
        err, dist, flip = map(torch.cat, (self.errors, self.distances, self.flips))
        return dict(rows=err.numel(), steps=self.calls, raw_large=self.positives,
                    mean_abs=err.mean().item(), p99_abs=err.quantile(.99).item(), max_abs=err.max().item(),
                    flips=flip.sum().item(), nearest_threshold=self.closest,
                    near={str(b):dict(rows=int((dist<=b).sum()),flips=int((flip & (dist<=b)).sum()))
                          for b in (1e-4,1e-3,1e-2)})


class EventProfile:
    def __init__(self, group, delta, max_calls):
        self.group, self.delta = group, delta
        count = 4 if group == "C" else 3
        self.events = [[torch.cuda.Event(enable_timing=True) for _ in range(count)] for _ in range(max_calls)]
        for events in self.events:
            for event in events:
                event.record()
        torch.cuda.synchronize()
        self.calls = self.readback_ns = 0
        self.device_actions = []

    def __call__(self, x):
        events = self.events[self.calls]
        self.calls += 1
        events[0].record()
        if self.group == "C":
            probs = torch.softmax(x, -1, dtype=torch.float32)
            events[1].record()
            top = probs.topk(2, dim=-1).values
            events[2].record()
            gap = top[:, 0] - top[:, 1]
        else:
            gap = fused_margin(x)
            events[1].record()
        actions = (gap < self.delta).long()
        events[-1].record()
        if self.group == "F":
            self.device_actions.append(actions)
            return actions
        start = time.perf_counter_ns()
        result = actions.tolist()
        self.readback_ns += time.perf_counter_ns() - start
        return result

    def summary(self):
        names = ["softmax","top2","gap_threshold_cast"] if self.group=="C" else ["fused_gap","threshold_cast"]
        counts = {}
        if self.group == "F":
            # Verify the actual values only after the final timing fence.
            values = torch.cat(self.device_actions)
            counts.update(decisions=values.numel(), raw_large=values.sum().item())
        return dict(**counts, calls=self.calls, route_readbacks=0 if self.group=="F" else self.calls, cpu_readback_ms=self.readback_ns/1e6,
                    cuda_ms={name:sum(e[i].elapsed_time(e[i+1]) for e in self.events[:self.calls])
                             for i,name in enumerate(names)})
