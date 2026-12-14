# Supported routers

Router selection belongs in the configuration file. All entries below use the
same `python -m vllm_dual run --config router.json` and
`python -m vllm_dual serve --config router.json` commands.

| Router | `router_type` | Decision | Configuration |
| --- | --- | --- | --- |
| [Comb-Jellies](https://github.com/meihant/comb_jellies_pub) | `comb_jellies` | Greedy model and span length, preserving the HF policy's usage state | [Example](../examples/routers/comb_jellies.json) |
| [Canary: `native_three_margin`](https://github.com/meihant/Canary) | `canary_native_three_margin` | Per-token sigmoid margin score at or above `router_large_threshold` selects the large model | [Example](../examples/routers/canary_native_three_margin.json) |
| GRPO switch policy | `grpo` (default) | Per-token large-model probability above `router_large_threshold` | [Example](../examples/routers/grpo.json) |

The published checkpoints use Qwen3-0.6B and Qwen3-8B. A checkpoint must match
the router architecture, feature layout, and model pair used to train it.
External router sources provide the original policy and checkpoint loader;
vLLM-Duo supplies inference features and manages model execution.

Run one router's setup below, then use the commands in the main README.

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
git clone https://github.com/meihant/Canary.git routers/canary
cp examples/routers/canary_native_three_margin.json router.json
```

`router_checkpoint` points to `checkpoints/native_three_margin.pt`. The adapter
uses the last small-model hidden state, sorted top-100 raw logits, and the input
embedding of its greedy candidate. It preserves the checkpoint's normalization
and FP16 feature storage, then evaluates the head in FP32. Its sigmoid predicts
the relative teacher probability margin; it is not a probability of correctness.

`router_large_threshold` accepts values from 0 to 1; higher values select the
large model less often. The example uses 0.5 as a starting value, not a
task-calibrated threshold. Immediate and queued execution are supported.

## GRPO switch policy

```bash
git lfs install --local
git lfs pull --include=grpo_switch_policy_2600.pt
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
merges route and token readback for GRPO and Canary when queueing is enabled.

Top-level fields are vLLM engine arguments, such as `model`, `max_model_len`,
`max_num_batched_tokens`, and `max_num_seqs`. Local inference and serving share
the same defaults and configuration loader.
