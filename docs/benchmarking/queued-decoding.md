# Tuning queued decoding

For online routing with `queue_large=true`, a request that selects the large
model waits for a private forward. Other requests can keep decoding with the
small model. The private model processes the positions it has missed since its
last forward. A single request can therefore contribute many input positions
to the batch, but only one new output token.

Set the following options in the same JSON file used by the local runner or
server. Keep your existing model paths, KV budgets and router settings.

| JSON field | Meaning | Default when omitted |
| --- | --- | --- |
| `max_num_seqs` | Maximum active requests | Set explicitly for batch experiments |
| `max_cudagraph_capture_size` | Largest captured input token count | vLLM automatic sizing |
| `additional_config.dual_model.queued_flush_positions` | Flush when queued input positions reach this count | Twice the maximum running request count |
| `additional_config.dual_model.queued_wait_rounds` | Maximum additional small forwards after the oldest pending route | One round, retaining the existing conditional grace round for margin V4 |

Both queue overrides take positive integers. An explicit waiting limit replaces
the V4 grace rule. The first limit reached triggers a flush. The scheduler
still drains if no small request can progress and splits private batches at
the configured token budget. The trigger is not a hard batch size limit.
`large_min_batch_size` and `large_max_wait_steps` belong to the separate
request gate for deterministic routing.

During ordinary decoding each runner keeps its accepted token IDs. The worker
only assembles the full private prefix on first use or after eviction. A
detailed trace reads the relevant token interval at the captured boundary.
Disable detailed traces for performance measurements with
`additional_config.dual_model.trace_path` set to JSON `null`.

Measure fixed-length throughput after warmup, then confirm with natural stops
on validation data. Include questions per second, generated lengths and
accuracy. Larger graph limits increase capture time and may use more memory.
Changing batch shapes may change greedy outputs. A longer wait can also
increase individual request latency.

## KV memory

`kv_cache_memory_bytes` sets the total budget for both runners. The JSON runner
splits it automatically unless a per-runner budget is specified. For direct
Python calls, set `auto_split_kv_cache=True` on `DualModelConfig`. To size
the pools manually, keep that option off and specify `small_kv_cache_bytes`
and `large_kv_cache_bytes`.

The worker calculates the KV bytes required for one maximum-length request
on each runner using the loaded cache specs, including attention groups,
page padding and sliding windows. Each runner receives its share of that
combined cost. With full attention and identical block sizes, this gives
both models the same number of pages after rounding down.

| Qwen3 pair | BF16 MiB per 16 tokens, small / large | Total GiB | Small / large GiB | Pages per runner |
| --- | --- | ---: | --- | ---: |
| 0.6B → 8B | 1.75 / 2.25 | 56 | 24.5 / 31.5 | 14,336 |
| 0.6B → 32B | 1.75 / 4 | 23 | 7 / 16 | 4,096 |

Each pool reserves one null block. For example, 4,096 pages leave 4,095
data pages. Eight requests of 8,192 tokens each need 4,096 data pages,
so allow extra space for this boundary case. The `DUAL_ALLOCATORS` log
reports each pool's page count and bytes per page.

## Canary batch settings

The following settings are starting points for Qwen3-0.6B and Qwen3-8B on
one GH200. The two 32-request settings came from five passes over the same
20 GSM8K validation prompts at router threshold 0.2. Check the results on
your own workload before choosing between them.

| Concurrent requests | Graph limit | Flush positions | Wait rounds | Goal |
| ---: | ---: | ---: | ---: | --- |
| 32 | 256 | 64 | 2 | More completed requests per second |
| 32 | 512 | 256 | 2 | More generated tokens per second |
| 128 | 1024 | 1024 | 2 | Starting point for sustained load |

The table gives explicit overrides. The engine defaults above still apply
when a caller omits the corresponding fields.

### Example for 32 concurrent requests

This Python snippet updates an existing Canary engine configuration. Retain the
model paths, router threshold, generation settings and cache sizes of your
baseline. The large-model threshold counts uncached positions requested by
the worker before optional private prefix-cache hits are applied.

```python
options.update(max_num_seqs=32, max_cudagraph_capture_size=256)
options["additional_config"]["dual_model"].update(
    queue_large=True,
    queued_flush_positions=64,
    queued_wait_rounds=2,
    merge_route_readback=True,
    trace_path=None,
)
```

For the JSON runner, set the same keys at the corresponding levels. For 128
requests, change `max_num_seqs` to 128 and both `max_cudagraph_capture_size`
and `queued_flush_positions` to 1024. Keep `queued_wait_rounds` at 2.

The graph limit must fit the batch token budget. A long prompt or a single
catch-up interval can exceed the queue trigger in one round.
