"""Track token membership for synchronous greedy repetition penalties."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _penalize(
    logits, seen, state, penalties, stride, vocab: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    penalty = tl.load(penalties + row)
    slot = tl.load(state + row * 3)
    epoch = tl.load(state + row * 3 + 1)
    latest = tl.load(state + row * 3 + 2)
    pos = seen + slot * vocab + col
    valid = col < vocab
    match = col == latest
    # Each column belongs to a single program, and each row has a unique slot.
    old = tl.load(pos, valid, 0)
    tl.store(pos, epoch, valid & match)
    mask = valid & ((old == epoch) | match)
    address = logits + row * stride + col
    x = tl.load(address, mask, 0.0)
    tl.store(address, tl.where(x > 0, tl.div_rn(x, penalty), x * penalty), mask)


class IncrementalPenalty:
    """Keep accepted output membership by request, never by transient batch row."""

    def __init__(self, public, capacity, *, include_prompt=True, text_vocab=None):
        self.include_prompt = include_prompt
        self.text_vocab = text_vocab
        self.public = public
        self.host = np.empty((capacity, 3), dtype=np.int32)
        self.free = list(range(capacity))
        self.slots = {}
        self.epoch = 0
        self.seen = None

    def install(self, runner):
        native = runner.sampler.apply_penalties

        def apply(logits, sampling_metadata, output_token_ids):
            if sampling_metadata.no_penalties:
                return logits
            batch = runner.input_batch
            if batch.frequency_penalties_reqs or batch.presence_penalties_reqs:
                # vLLM tracks counts as well as membership for these penalties.
                return native(logits, sampling_metadata, output_token_ids)
            # Co-LLM masks the defer ID and padding before sampling. Its two
            # runners have different physical widths but the same text prefix.
            view = logits
            if self.text_vocab is not None:
                if logits.shape[-1] < self.text_vocab:
                    raise ValueError("Invalid shared text vocabulary")
                view = logits[:, :self.text_vocab]
            self.apply(view, batch.req_ids, sampling_metadata.repetition_penalties)
            return logits

        runner.sampler.apply_penalties = apply

    def apply(self, logits, ids, penalties):
        n, vocab = logits.shape
        if not n:
            return logits
        if logits.dtype != torch.float32 or logits.stride(1) != 1 or n != len(ids):
            raise ValueError(
                "Expected contiguous vocabulary axis and FP32 vLLM sampler logits"
            )
        if (
            penalties.shape != (n,)
            or not penalties.is_contiguous()
            or penalties.device != logits.device
            or penalties.dtype != torch.float32
        ):
            raise ValueError(
                "Expected one FP32 penalty per request on the logits device"
            )
        if self.seen is None:
            self.seen = torch.zeros(
                (len(self.host), vocab), device=logits.device, dtype=torch.int32
            )
        if self.seen.shape[1] != vocab or logits.device != self.seen.device:
            raise ValueError("Runners must share the same vocabulary and device")

        requests = self.public.requests
        for row, rid in enumerate(ids):
            request = requests[rid]
            tokens = request.output_token_ids
            size = len(tokens)
            entry = self.slots.get(rid)
            if entry is None:
                if not self.free:
                    # A preempted request can remain in requests. Recover its
                    # prefix if it returns, and never evict a row in this step.
                    active = set(ids)
                    for stale in self.slots.keys() - active:
                        self.free.append(self.slots.pop(stale)[0])
                slot = self.free.pop()
                previous, old_size, epoch = None, 0, 0
            else:
                slot, previous, old_size, epoch = entry
            if previous is not tokens or size < old_size or size > old_size + 1:
                self.epoch += 1
                epoch = self.epoch
                # Seed from the public prompt once, never the private catch-up
                # prompt. Recover a missing suffix after eviction or fallback.
                prefix = request.prompt_token_ids if self.include_prompt else []
                if prefix and self.text_vocab is not None:
                    prefix = [i for i in prefix if i < self.text_vocab]
                if prefix or size > 1:
                    index = torch.as_tensor(
                        prefix + tokens, device=logits.device, dtype=torch.long
                    )
                    self.seen[slot].index_fill_(0, index, epoch)
            self.slots[rid] = (slot, tokens, size, epoch)
            self.host[row] = slot, epoch, tokens[-1] if size else -1
        state = torch.from_numpy(self.host[:n]).to(logits.device, non_blocking=True)
        _penalize[(n, triton.cdiv(vocab, 1024))](
            logits, self.seen, state, penalties, logits.stride(0), vocab, 1024
        )
        return logits
