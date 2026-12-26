"""Isolated synchronous Canary experiments."""
import json
from collections import Counter
import numpy as np


class Shared:
    def __init__(self, size):
        self.size = size
        self.slots = {}
        self.free = []
        self.generation = 0

    def release(self, rid):
        if rid in self.slots:
            self.free.append(self.slots.pop(rid)[0])

    def view(self, r):
        n = len(r.prompt_token_ids) + len(r.output_token_ids)
        if r.req_id not in self.slots:
            self.generation += 1
            a = self.free.pop() if self.free else np.empty(self.size, np.int32)
            a[:n] = r.prompt_token_ids + r.output_token_ids
            self.slots[r.req_id] = [a, self.generation, n]
        a, gen, length = self.slots[r.req_id]
        if n != length:
            raise RuntimeError("shared prefix length mismatch")
        r.shared_generation = gen
        view = a[:n].view()
        view.flags.writeable = False
        return view

    def commit(self, r, token):
        slot = self.slots[r.req_id]
        assert r.shared_generation == slot[1]
        assert slot[2] + 1 == len(r.prompt_token_ids) + len(r.output_token_ids)
        slot[0][slot[2]] = token
        slot[2] += 1


def candidates(w, pending):
    blocked = {k for k, _ in pending}
    runner = w.model_runner
    return tuple((rid, id(r), len(r.output_token_ids), r.num_computed_tokens,
                  tuple(map(tuple, r.block_ids)), i)
                 for i, rid in enumerate(runner.input_batch.req_ids)
                 if rid not in blocked and (r := runner.requests.get(rid)) is not None)


def bucket(side, rows, positions, context):
    return f"{side}/{max(1,int(rows)).bit_length()}/{int(positions).bit_length() if side=='L' else 0}/{min(4,int(context)//1024)}"


class Policy:
    def __init__(self, filename):
        with open(filename) as f:
            self.cost = json.load(f)
        self.counts = Counter()
        self.rows = self.positions = 0.

    def observe(self, queued):
        self.rows = .8 * self.rows + .2 * len(queued)
        self.positions = .8 * self.positions + .2 * sum(p for _, p in queued)

    def flush(self, s, pos, age, no_small):
        cfg = s.dual_model_config
        n, q = len(s.running), len(s.pending_large)
        m = n-q
        if s.draining_large or no_small or m<=0 or pos >= s.max_num_scheduled_tokens:
            reason, fire = "drain", True
        elif age >= min(4, cfg.queued_wait_rounds+1):
            reason, fire = "hard_wait", True
        elif not self.cost:
            reason, fire = "occupancy", (q*4>=n or age>=cfg.queued_wait_rounds or pos>=cfg.queued_flush_positions)
        else:
            ctx = sum(r.num_tokens for r in s.running)/n
            dr,dp = max(1,round(self.rows)),max(1,round(self.positions))
            def lookup(side,b,p=0):
                return self.cost[bucket(side,b,p,ctx)]
            try:
                saving = lookup("L",q,pos)+lookup("L",dr,dp)-lookup("L",q+dr,pos+dp)
                lost = max(0,lookup("S",m) - lookup("S",n)*m/n)
                fire = saving <= lost or pos+dp>s.max_num_scheduled_tokens
                reason = "cost"
            except KeyError:
                reason, fire = "static_unknown", (pos>=cfg.queued_flush_positions or age>=cfg.queued_wait_rounds)
        self.counts[reason+("_flush" if fire else "_wait")] += 1
        return fire
