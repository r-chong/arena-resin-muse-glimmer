# Measurements

All numbers come from one H100 80 GB in the Modal environment
`muse-glimmer-resin`, with the engine's own `/v1/completions` server driven by
the shared grader client (`grader.replay` from `/shared/bench/muse_grader`).
The scored workload is held out on the host, so these replays use development
prompts rendered with the checkpoint's own `chat_template.jinja` and the
protocol's arrival model: gamma session gaps with CV 1.5 for short function
calls and 1.0 elsewhere, gamma think times for later chat and long multi-turn
turns, and HLS's latency targets per category.

| File | Contents |
| --- | --- |
| `smoke-development.json` | Fixture replay: tokens, text, finish reason, usage, concurrency, grader contract |
| `decode-profile.json` | Decode step time against the projection-GEMM time and the measured bandwidth floor; prefill rate by prompt length |
| `dependency-audit.json` | Installed packages in the serving image; no forbidden package present or importable |
| `bench-*.json` | Timed development replays. `normalized_latency_geomean` is the HLS per-request `max(ttft/target, tpot/target)`, geometric mean |
| `calibration-*.json` | Teacher-forced mismatch rate of a replay against the pinned HF BF16 reference |
| `prefix-reuse-*.json` | Reuse-enabled versus reuse-disabled replays of one schedule, and their token-level parity |

`normalized_latency_geomean` is not a score: the HLS score divides a matched
baseline's value by the arm's. Lower is better here.
