# Supported routers

Router selection belongs in the configuration file. All entries below use the
same `python -m vllm_dual run --config router.json` and
`python -m vllm_dual serve --config router.json` commands.

| Router | `router_type` | Decision | Configuration |
| --- | --- | --- | --- |
| Entropy | `entropy` | Normalized entropy ≥ threshold | [Example](../examples/routers/entropy.json) |
| Random | `random` | Start on the small model, then draw the next route using the threshold as the large-model probability | [Example](../examples/routers/random.json) |
| Force SLM | `force_slm` | Always accept the small model | [Example](../examples/routers/force_slm.json) |
| Force LLM | `force_llm` | Always defer to the large model | [Example](../examples/routers/force_llm.json) |
| R2R | `r2r` | Classifier sigmoid ≥ threshold | [Example](../examples/routers/r2r.json) |
| CITER | `citer` | Confidence < threshold | [Example](../examples/routers/citer.json) |
| Co-LLM | `collm` | Defer probability > threshold | [Example](../examples/routers/collm.json) |
| [Comb-Jellies](https://github.com/meihant/comb_jellies_pub) | `comb_jellies` | Greedy model and span length, preserving the HF policy's usage state | [Example](../examples/routers/comb_jellies.json) |
| [Canary: `native_three_margin`](https://github.com/meihant/canary_pub) | `canary_native_three_margin` | Per-token sigmoid margin score at or above `router_large_threshold` selects the large model | [Example](../examples/routers/canary_native_three_margin.json) |
| GRPO switch policy | `grpo` (default) | Per-token large-model probability above `router_large_threshold` | [Example](../examples/routers/grpo.json) |

Entropy, R2R, Comb-Jellies and Canary use Qwen3-0.6B and Qwen3-8B in
these examples. CITER and Co-LLM use Qwen3-32B as the large model. A checkpoint must match
the router architecture, feature layout, and model pair used to train it.
External router sources provide the original policy and checkpoint loader;
vLLM-Duo supplies inference features and manages model execution.

Run one router's setup below, then use the commands in the main README.

All examples use a single GPU and greedy decoding. Set `temperature` to 0
on server requests. The example thresholds are starting values. Both local
generation and serving use the same vLLM worker for the two model forwards.
Use trusted source checkouts for adapters that import external Python code.

## Entropy

```bash
cp examples/routers/entropy.json router.json
```

This policy computes Shannon entropy from the small model's raw logits in
FP32 before sampling penalties. Divide by the natural logarithm of the full
vocabulary size. A normalized score at or above the threshold in [0, 1]
selects the large model. Convert an old threshold in nats by dividing by
`log(vocab_size)` as well.

Random and forced policies also run without checkpoints. Random uses
`router_seed`, request ID and accepted output position. Both forced policies
keep both models resident and exercise the dual scheduler. For single-model
throughput, use the pure model entry points in canary_pub.

## R2R

```bash
mkdir -p checkpoints
huggingface-cli download nics-efc/R2R_router_collections \
  'Qwen3-0.6B+Qwen3-8B/default_router.pt' \
  --revision a5bbf390c9811f68dcf71150175c3034b7a6ba97 --local-dir checkpoints
cp 'checkpoints/Qwen3-0.6B+Qwen3-8B/default_router.pt' checkpoints/default_router.pt
cp examples/routers/r2r.json router.json
```

The adapter implements the published [R2R classifier](https://github.com/thu-nics/R2R/blob/3ea01d0c47a74eb6fec1c736784f060193c75583/r2r/models/router.py)
for this checkpoint. It uses the final hidden state, the resident small model's
embedding of the raw greedy candidate and the top 100 sorted raw logits. The
classifier runs in FP32. It requires no extra language model or router source.

## CITER

```bash
huggingface-cli download Qwen/Qwen3-32B --local-dir models/Qwen3-32B
huggingface-cli download nics-efc/CITER_Qwen3_0_6B_Qwen3_32B confidence_model.pth \
  --revision e9575a67afaeae39d134bd4ae10ffa2b26e78da1 --local-dir checkpoints
cp examples/routers/citer.json router.json
```

The confidence head consumes the final Qwen3-0.6B hidden state in BF16.
Increasing the threshold sends **more** tokens to Qwen3-32B. Allow enough
GPU memory for both models, KV caches and workspace. Both 32B examples
allocate 3 GiB for the large model's KV cache.

## Co-LLM

```bash
huggingface-cli download Qwen/Qwen3-32B --local-dir models/Qwen3-32B
huggingface-cli download nics-efc/CoLLM_Qwen3_0_6B \
  --revision 68800c978075da174098c45683dfe4fab936ee2c --local-dir models/CoLLM_Qwen3_0_6B
cp examples/routers/collm.json router.json
```

Keep `model` pointed at the full trained Co-LLM small model. Its output head
contains the learned defer row, so no separate router checkpoint is needed.
The worker reads the sigmoid of the defer logit (ID 151669), verifies the
shared vocabulary, and restricts both samplers to token IDs below 151669.

## Comb-Jellies

```bash
git clone https://github.com/meihant/comb_jellies_pub.git routers/comb_jellies
bash routers/comb_jellies/model/qwen3-0.6b-to-8b/assemble.sh
mkdir -p checkpoints
cp routers/comb_jellies/model/qwen3-0.6b-to-8b/*.pt checkpoints/comb_jellies.pt
cp examples/routers/comb_jellies.json router.json
```

`router_source` points to the Comb-Jellies checkout and `router_checkpoint` to
the assembled checkpoint. The adapter reuses `vllm_span_router.SpanRouter`,
including conditional span lengths and accumulated large-token usage. It uses
greedy decisions (`router_large_threshold: 0.5`) and supports immediate or
queued large-model execution. Merged route readback is not supported.

## Canary: `native_three_margin`

```bash
git clone https://github.com/meihant/canary_pub.git routers/canary
cp examples/routers/canary_native_three_margin.json router.json
```

`router_source` accepts the Canary checkout or its `tools/vllm_duo` directory.
`router_checkpoint` points to `checkpoints/native_margin_three_0.6_8B.pt` in that checkout.
The checkout supplies `tools/vllm_duo/router.py` and owns the policy.
The adapter uses the last small-model hidden state, sorted top-100 raw logits,
and the input embedding of its greedy candidate. It preserves the checkpoint's normalization
and FP16 feature storage, then evaluates the head in FP32. Its sigmoid predicts
the relative teacher probability margin; it is not a probability of correctness.

`router_large_threshold` accepts values from 0 to 1; higher values select the
large model less often. The example uses 0.5 as a starting value, not a
task-calibrated threshold. Immediate and queued execution are supported.

## GRPO switch policy

```bash
git lfs install --local
git lfs pull --include=examples/routers/grpo_switch_policy_2600.pt
cp examples/routers/grpo.json router.json
```

The loader verifies that the frozen backbone matches the small model. Set
`router_checkpoint` to use another compatible checkpoint. Thresholds are in
the range 0.1–0.9. Existing `generate` and `benchmark` commands remain available.

## Shared execution settings

Settings under `additional_config.dual_model` include `router_type`,
`router_checkpoint`, `router_source` (for external policies), and
`router_large_threshold`. `queue_large: false` runs selected large-model work
immediately; `true` batches pending work. `merge_route_readback: true` additionally
merges route and token readback for token policies when queueing is enabled.
Comb-Jellies handles spans and requires separate readback.

Queued synchronous greedy decoding without private prefix caching enables
`incremental_penalty`, `incremental_blocks`, `reuse_packed_history`,
`compact_steps` and `overlap_sampling` by default. Set any field to `false`
to opt out. Both host and device decisions support these settings. Incremental
page reuse requires a single full-attention group. Hybrid models use the
native block allocator. See [queue settings](benchmarking/queued-decoding.md).

Top-level fields are vLLM engine arguments, such as `model`, `max_model_len`,
`max_num_batched_tokens`, and `max_num_seqs`. Local inference and serving share
the same defaults and configuration loader.

On Hopper and newer GPUs, the optional FlashInfer autotuner can run a full
`max_num_batched_tokens` forward after allocating the KV cache. Set
`VLLM_ENABLE_FLASHINFER_AUTOTUNE=0` for dense FlashAttention workloads that
do not need this pass. The default is `1`. This switch preserves CUDA graph
capture, the regular attention warmup and the configured KV cache size.


## Legacy V4 and phase 2

`python -m vllm_dual generate --variant v4 --models models --prompt "Hello"`
uses the fused 0.2 probability-margin policy with the shared queue defaults.
It does not use Canary weights. The phase 2 benchmarks can still set
`margin_delta` and `merge_margin_readback` explicitly. Use a separate
configuration for margin routing and for the named routers above.
