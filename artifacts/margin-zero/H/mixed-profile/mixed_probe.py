import ctypes
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl


@triton.jit
def h_mix_start(ptr):
    tl.store(ptr, 1)


@triton.jit
def h_mix_lm(ptr):
    tl.store(ptr, 2)


@triton.jit
def h_mix_stop(ptr):
    tl.store(ptr, 3)


class MixedProbe:
    def __init__(self, worker):
        self.worker = worker
        self.active = None
        self.rows = []
        lib = ctypes.CDLL(str(Path("activity.so").resolve()))
        lib.now_ns.restype = ctypes.c_uint64
        lib.finish_trace.restype = ctypes.c_size_t
        self.lib = lib
        self.mark = torch.zeros(1, dtype=torch.int32, device=worker.device)
        for kernel in (h_mix_start, h_mix_lm, h_mix_stop):
            kernel[(1,)](self.mark)
        self.events = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                       for _ in range(1024)]
        for pair in self.events:
            for evt in pair:
                evt.record()
        torch.cuda.synchronize()
        large = worker.large_model_runner
        native_flush = worker._flush_large
        native_logits = large.model.compute_logits

        def flush(output, keys):
            plans = [worker.pending_large[k][0] for k in keys]
            kinds = {"first" if rid not in large.requests else "one" if plan.large_delta == 1 else "catchup"
                     for (rid,_), plan in zip(keys, plans)}
            if len(kinds) < 2:
                return native_flush(output, keys)
            q = [plan.large_delta for plan in plans]
            kv = [plan.large_before for plan in plans]
            row = dict(flush_id=self.flush_id, rows=len(keys), positions=sum(q), max_q=max(q),
                       median_context=median(kv), max_context=max(kv))
            self.active = row
            result = native_flush(output, keys)
            row["committed_ns"] = lib.now_ns()
            self.rows.append(row)
            self.active = None
            return result

        self.flush_id = 0
        def counted_flush(output, keys):
            self.flush_id += 1
            return flush(output, keys)

        def execute(batch):
            if self.active is None:
                return type(large).execute_model(large, batch)
            assert batch.total_num_scheduled_tokens == self.active["positions"]
            start, stop = self.events[len(self.rows)]
            h_mix_start[(1,)](self.mark)
            start.record()
            result = type(large).execute_model(large, batch)
            stop.record()
            h_mix_stop[(1,)](self.mark)
            self.active["runner_return_ns"] = lib.now_ns()
            return result

        def logits(hidden, *args, **kwargs):
            if self.active is not None:
                self.active["lm_entry_ns"] = lib.now_ns()
                h_mix_lm[(1,)](self.mark)
            return native_logits(hidden, *args, **kwargs)

        worker._flush_large = counted_flush
        large.execute_model = execute
        large.model.compute_logits = logits
        lib.start_trace()

    def finish(self):
        lost = self.lib.finish_trace()
        assert lost == 0, f"dropped kernel records: {lost}"
        for row, (start,stop) in zip(self.rows, self.events):
            row["event_ms"] = start.elapsed_time(stop)
        return self.rows
