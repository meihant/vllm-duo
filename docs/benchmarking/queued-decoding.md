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
