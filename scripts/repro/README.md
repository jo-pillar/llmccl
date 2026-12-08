# Experiment scripts

Follow [Setup](../../README.md#3-setup), then run the artifact evaluation
entry inside the container:

```bash
./scripts/repro/fig9_h800.sh
```

This runs the 22 cases in Fig. 9(c)(d) with two hours of search per case and
a ten-hour SyCCL solve limit. By default, the solver handles one case at a
time. FlowSim-rs evaluates candidates during search.
The final LLM-CCL, SyCCL, and NCCL bandwidths in `results/fig9_h800.csv` come
from SyCCL, in GiB/s. The plot is `results/fig9_h800.png`. To repeat the
experiment, choose a fresh `--suffix`.

## Configuration

Export variables or set them in `scripts/repro/repro.env`, copied from
[`repro.env.example`](repro.env.example). Environment values take precedence.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_CCL_MODEL` | `openai/deepseek-v4-flash` | LiteLLM model route |
| `LLM_CCL_API_BASE` | `http://127.0.0.1:8000/v1` | OpenAI-compatible endpoint |
| `LLM_CCL_API_KEY` | empty | Endpoint credential |
| `LLM_CCL_JOBS` | `8` | Concurrent searches |
| `LLM_CCL_SYCCL_JOBS` | `1` | Concurrent SyCCL baseline solves |
| `LLM_CCL_SYCCL_THREADS` | `8` | SyCCL threads per baseline solve |
| `LLM_CCL_SYNTHESIZE_BIN` | `syccl/build/synthesize` | SyCCL executable |
| `LLM_CCL_FLOW_SIM_BIN` | `.../flow-sim-rs/target/release/flow-sim-rs` | FlowSim-rs executable |
| `LLM_CCL_RUN_ROOT` | `runs/llm-ccl` | Experiment bundles |
| `LLM_CCL_RESULTS` | `results/` | Collected tables and plots |
| `LLM_CCL_RESIM_TIMEOUT` | `1800` | Seconds per selected-schedule simulation stage |
| `LLM_CCL_BASELINE_TIMEOUT` | `1800` | Seconds per baseline simulation call after synthesis |
| `FIG9_H800_BUNDLE` | `runs/llm-ccl/h800_multirail/fig9-h800` | Input to the time-to-target and best-score scripts |

The H800 driver sets its search and synthesis budgets. For the supplemental
drivers, `LLM_CCL_SEARCH_TIMEOUT` (7,200 seconds), `LLM_CCL_MAX_GENERATIONS`
(160), `LLM_CCL_K_CANDIDATES` (4), `LLM_CCL_SYCCL_TIMEOUT` (36,000 seconds),
and `LLM_CCL_SKIP_SYCCL_SOLVE` (0) configure those stages when used.

## Supplemental scripts

These filenames predate the current draft's figure numbering.

| Script | Corresponding paper experiment | Output or limitation |
| --- | --- | --- |
| `fig9a_stability.sh` | Fig. 10(a) | Repeated searches and a coefficient of variation table (`LLM_CCL_REPEATS=10`) |
| `fig9b_scale.sh` | Fig. 10(b) | LLM-CCL bandwidth and FlowSim-rs ring/tree estimates on the scalable Clos topology |
| `fig9c_time_to_beat.sh` | Fig. 10(c) | H800 time-to-target estimate using FlowSim-rs and the Fig. 9 bundle. Set `LLM_CCL_ALLOW_NO_BEAT=1` to keep a run that reaches no baseline. |
| `fig10_backbone.sh` | Fig. 12 | Per-model CSVs. Set `LLM_CCL_BACKBONES` to a comma-separated list of LiteLLM routes. |
| `fig11a_iterative.sh` | Fig. 13(a) | Best-score updates extracted from the Fig. 9 bundle. The log omits rounds without improvements. Set `LLM_CCL_ALLOW_FLAT=1` to keep a flat trace. |
| `fig11b_ablation.sh` | Fig. 13(b) | Per-variant CSVs. Use `LLM_CCL_VARIANTS` to select variants. |
| `run_all.sh` | H800 and supplemental simulations | Set `SKIP` to omit stages, e.g. `SKIP=fig9_h800`. `--quick` applies to supplemental drivers and skips Fig. 9(c)(d) and its downstream scripts. |

The supplemental `--quick` flag generally reduces the number of cases. The
search timeout stays at `LLM_CCL_SEARCH_TIMEOUT`. Several supplemental
scripts accept `--suffix S` to change the bundle and output names. A bundle
can be reused only when it has the requested cases. For independent stability
repeats use a fresh suffix.

`collect.py` is the general exporter for the supplemental scripts. Its
`syccl_algbw_gbps` is the LLM-CCL re-simulation bandwidth in decimal GB/s.
Its `flow_algbw_gbps`, `ring_algbw_gbps`, and `tree_algbw_gbps` are FlowSim-rs
estimates. It reports missing cases and can enforce completeness with
`--strict`.
