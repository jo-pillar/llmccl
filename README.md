# LLM-CCL code artifact

Artifact for **LLM-CCL: An LLM-Driven Generator for Efficient Collective
Communication Schedules**. LLM-CCL uses a modified
[SimpleTES](https://github.com/wq-will/SimpleTES) search runtime, TopoDSL, and
FlowSim-rs to generate schedules. The archive bundles SyCCL as a separate
tool for evaluating schedules and producing its own baseline.

For artifact evaluation, follow [Setup](#3-setup) and run the
[Fig 9 case study](#4-run-the-fig-9-case-study).

## 1. Evaluation scope

The evaluation case study covers **Fig. 9(c)(d)**. It runs AllGather and AllToAll
on a simulated 256-GPU H800 multi-rail topology. The output includes LLM-CCL,
the NCCL ring and PXN AllToAll baselines, and the SyCCL baseline where its
solver returns a schedule. ForestColl, Recursive Doubling, and Pairwise
Exchange are outside this case study. New searches can produce different
schedules; the evaluation focuses on reuse of the workflow.

[Other experiments](#6-other-experiments) describes supplemental scripts for
reusing parts of the workflow. The V100 measurements in Fig. 9(a)(b) and the
training results in Table I require the original GPU environment.

## 2. At a glance

```text
prepare → search (FlowSim-rs) → select
```

**Schedule generation.** `prepare` renders each case's inputs. `search`
proposes candidates through the model endpoint and uses FlowSim-rs for
verification, scoring, and feedback. `select` picks the best completed valid
plan. These stages run without building or calling SyCCL.

**Fig. 9 evaluation.** The same SyCCL simulator measures completion time for
the selected LLM-CCL schedule and the included baselines, under the same
configuration for each case. The driver also calls the SyCCL solver to
generate its baseline schedule.

## 3. Setup

From the repository root or the extracted `llm-ccl-open/` directory, run
on an x86-64 Linux host with Docker. The image includes the Python environment
and both simulators; the H800 simulation runs on CPU.

```bash
docker build --platform linux/amd64 -t llm-ccl-ae:ubuntu22.04 .
docker run --name llm-ccl-ae --init -it llm-ccl-ae:ubuntu22.04
```

Run the remaining commands inside the container. `runs/` and `results/` stay
there; reopen the same container with `docker start -ai llm-ccl-ae`.

Set `LLM_CCL_MODEL` to `openai/<served-model-id>` and point
`LLM_CCL_API_BASE` to an OpenAI-compatible endpoint that supports streaming
chat completions and is reachable from the container. Use the paper's
[DeepSeek-V4 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
checkpoint or record the substitute you use for evaluation.

```bash
export LLM_CCL_MODEL=openai/deepseek-v4-flash
export LLM_CCL_API_BASE=https://model.example.org/v1
read -rsp 'API key: ' LLM_CCL_API_KEY
export LLM_CCL_API_KEY
printf '\n'
```

## 4. Run the Fig 9 case study

```bash
./scripts/repro/fig9_h800.sh
```

The driver runs 22 AllGather and AllToAll cases on a simulated 256-GPU H800
cluster. Each case has a two-hour search limit with FlowSim-rs scoring; SyCCL
computes the final bandwidths and has a ten-hour limit for its baseline solve.
Find the run bundles under `runs/` and the CSV and plot at
`results/fig9_h800.csv` and `results/fig9_h800.png`.

## 5. Pipeline and bundle layout

### Stages

| Stage | Requires | Produces |
| --- | --- | --- |
| `prepare` | agent env only | `cases/<case>/{config.json,topodsl.py,instruction.txt,init_program.py}`, `manifest.json` |
| `search` | FlowSim-rs + model endpoint | `cases/<case>/search/attempt-NNNN/{search.log,eval_artifacts/,checkpoints/}` |
| `select` | search artifacts | `cases/<case>/best/{candidate-config.json,candidate-sketch.json,flow-sim.json}` |
| `nccl-baseline` | FlowSim-rs + selection | `reports/nccl_baseline_report.{json,csv}` |
| `syccl-solve` | built SyCCL | `cases/<case>/syccl-solve/{config.json,result.json}` |
| `resim` | selection + both binaries | `cases/<case>/resim/{flow-sim.json,translated.json,resim.json}` |
| `time-to-beat` | FlowSim-rs + solve results + search logs | `reports/time_to_beat.{json,csv}` |
| `report` | manifest only | `reports/report.{json,csv}` |

`run` composes `prepare → search → select → resim → report`, and it always calls
`prepare` first, so it **refuses an existing launch id** (`FileExistsError`). To resume,
call the stages individually; to start over, pass a new `--launch-id`. `--with-syccl-solve` appends a
separate SyCCL solve pass **after** `resim` and before `report`; the search never depends
on it. `run` does not call `nccl-baseline` or `time-to-beat` — invoke those separately.

### Bundle layout

```text
runs/llm-ccl/<project>/<launch-id>/
├── manifest.json                     # per-case state; the source of truth
├── cases/<case-id>/
│   ├── config.json                   # SyCCL-shaped case config (rendered)
│   ├── topodsl.py, instruction.txt, init_program.py
│   ├── search/attempt-0001/
│   │   ├── search.log                # best-score update events
│   │   └── eval_artifacts/scheme1_direct_events/eval_<timestamp>/
│   │       ├── candidate-config.json, candidate-sketch.json
│   │       ├── metrics.json, flow-sim-manifest.json
│   │       └── flow-sim-inputs/<candidate>/candidate-sketch.json
│   ├── best/                         # selected candidate (copied by `select`)
│   ├── syccl-solve/result.json       # original SyCCL MILP baseline
│   └── resim/resim.json              # ← the paper's number, field "Time" (µs)
└── reports/
    ├── report.{json,csv}
    ├── nccl_baseline_report.{json,csv}
    └── time_to_beat.{json,csv}
```

Stages are resumable: `search` skips already-successful cases and creates a new
`attempt-NNNN` for failed ones, and `resim` skips a case only while its `resim` state is
still `succeeded` (a fresh `select` resets that state, so re-selecting re-runs `resim`).
Everything under `runs/` is git-ignored.

## 6. Other experiments

These supplemental scripts demonstrate reuse of the pipeline on other
experiments. Run them in the container after [Setup](#3-setup). The
time-to-target and best-score scripts read the Fig. 9(c)(d) bundle.
See the [script reference](scripts/repro/README.md) for configuration and
limitations.

### 6.1 Scalability, 256 → 16,384 GPUs (Fig. 10b)

**What the paper claims.** Across 7 cluster sizes × 2 message sizes (256 KB, 16 MB),
LLM-CCL beats NCCL in all 14 cases, with arithmetic-mean speedups of 356.65× (256 KB)
and 30.03× (16 MB). Its algorithm bandwidth drops only 4.69× / 1.09× from 256 to
16,384 GPUs (NCCL: 64.00× / 54.56×), sustaining 10.69–11.75 GB/s at 16 MB.

```bash
cases=""
for h in 16 32 64 128 256 512 1024; do
  cases="$cases --case ${h}hosts-$((h*16))gpu-allgather-262144B"
  cases="$cases --case ${h}hosts-$((h*16))gpu-allgather-16777216B"
done
./llm-ccl.sh prepare v100_dgx2_clos_scale --launch-id fig9b $cases
B=runs/llm-ccl/v100_dgx2_clos_scale/fig9b

./llm-ccl.sh search "$B" --model "$LLM_CCL_MODEL" --api-base "$LLM_CCL_API_BASE" --api-key "$LLM_CCL_API_KEY" \
  --max-generations 160 --k-candidates 4 --search-timeout 7200 --jobs 8
./llm-ccl.sh select "$B"
./llm-ccl.sh nccl-baseline "$B"
./llm-ccl.sh resim "$B"
./llm-ccl.sh report "$B"
```

Scale names run `16hosts-256gpu`, `32hosts-512gpu`, … `1024hosts-16384gpu` (16 GPUs per
host). `--quick` deliberately stays at 256 GPUs with one size: SyCCL re-simulation at 1,024+
GPUs writes a translated schedule of hundreds of MB and does not fit a review slot.
For the full sweep, raise `LLM_CCL_RESIM_TIMEOUT` (default 1800 s) or expect the large
scales to be reported as `resim_status=running/failed` rather than measured.

The project defines 21 cases (7 scales × 3 sizes); selecting only 256 KB and
16 MB gives the paper's 14. The third size (1 GB) is available if you want the full
matrix. SyCCL times out at these scales, as reported, so `syccl-solve` is not required
here. Finish with `collect.py` as described in [Section 7](#7-turning-resimjson-into-algorithm-bandwidth) to get `results/fig9b_scale.csv`.

### 6.2 Run-to-run stability (Fig. 10a)

**What the paper claims.** The 5 %-of-best band in the paper is a per-repeat comparison; `fig9a_cv.py` reports the
mean and coefficient of variation, and the per-repeat CSVs carry the raw values you need
for the band.

Ten independent 2-hour searches at 256 KB, 16 MB and 1 GB
on 256-GPU H800 give coefficients of variation of 1.5 %, 2.7 % and 4.4 %; all ten
256 KB runs and seven of ten runs at each larger size land within 5 % of the best.

Ten repeats × three sizes = 30 searches × 2 h. This is the most expensive experiment
in the artifact. A reduced version (three repeats) already shows whether the spread is
in the same range. Each repeat needs its own bundle — `search` resumes a bundle instead
of repeating it, so a new `--launch-id` is required per repeat (reusing one makes `run`
abort at `prepare`, and `search` would skip the succeeded cases):

```bash
for r in $(seq -w 1 10); do
  ./llm-ccl.sh run h800_multirail --launch-id "stability-$r" \
    --case 32hosts-256gpu-allgather-262144B \
    --case 32hosts-256gpu-allgather-16777216B \
    --case 32hosts-256gpu-allgather-1073741824B \
    --model "$LLM_CCL_MODEL" --api-base "$LLM_CCL_API_BASE" --api-key "$LLM_CCL_API_KEY" \
    --max-generations 160 --k-candidates 4 --search-timeout 7200 --jobs 3
  agent/.venv/bin/python scripts/repro/collect.py \
    "runs/llm-ccl/h800_multirail/stability-$r" \
    --output "results/fig9a_stability-$r.csv"
done
```

Each repeat needs a fresh bundle; the script refuses to reuse an existing
`stability-NN` (a re-run would reuse the same candidates and report a fake CV of 0).
Add `--suffix` or remove the old bundle to start a new repeat.

Each bundle then holds one repetition per size. `fig9a_cv.py` aggregates them:
it writes `results/fig9a_cv.csv` with the mean and coefficient of variation per size and
`fig9a_cv.png`. With a single repeat the CV is not defined and the script says so.

### 6.3 Time to target (Fig. 10c, FlowSim proxy)

**What the paper claims.** Across matched cases, LLM-CCL reaches the SyCCL quality
target in a median of 1,412 s (145 s – 1.8 h) and the ForestColl target in a median of
305 s (172 s – 5,466 s); on the 64 MB and 256 MB H800 cases it is 3.32× and 7.70×
faster than SyCCL finishes synthesis.

```bash
# Reuse the completed Fig. 9(c)(d) bundle, including its SyCCL solve results.
B=runs/llm-ccl/h800_multirail/fig9-h800
./llm-ccl.sh time-to-beat "$B" --algorithm ring --algorithm tree
cat "$B/reports/time_to_beat.csv"
```

Key columns: `first_exceed_search_seconds` (active search time, excludes queueing),
`first_exceed_attempt_seconds` (wall-clock from attempt start), `canonical_score`,
`canonical_time_us`. Comparisons use strict `>`: a tie does not count as beating the
baseline.

`time-to-beat` re-scores the logged candidates and the baselines with **FlowSim-rs**
under one SyCCL-shaped config. It measures *when the search first matched a baseline's
quality*, not the absolute bandwidth the paper plots. It does not produce the ForestColl
target (no implementation ships) and has no V100 counterpart, so treat it as a proxy for
Fig. 10(c). If your baseline config lives outside the bundle, pass
`--case-metadata-csv` with `case_id, syccl_config, syccl_result` columns.

### 6.4 Backbone sensitivity (Fig. 12)

**What the paper claims.** On 256-GPU H800 AllGather (11 sizes), all three backbones
produce legal schedules; GPT-5.6-Sol is equal or better in 9 of 11 cases (strictly
better in 7); Qwen3.5-27B is 67 % lower on average.

```bash
export GPT_MODEL=openai/my-gpt-model
export QWEN_MODEL=openai/my-qwen-model
cases=$(for s in 1024 4096 16384 65536 262144 1048576 4194304 16777216 67108864 268435456 1073741824; do
          printf -- '--case 32hosts-256gpu-allgather-%sB ' "$s"; done)

i=0
for m in "$GPT_MODEL" "$QWEN_MODEL" "$LLM_CCL_MODEL"; do
  i=$((i + 1))
  slug=$(printf '%s' "${m##*/}" | tr -c '[:alnum:].-' '_')
  ./llm-ccl.sh run h800_multirail --launch-id "backbone-0$i-$slug" $cases \
    --model "$m" --api-base "$LLM_CCL_API_BASE" --api-key "$LLM_CCL_API_KEY" \
    --max-generations 160 --k-candidates 4 --search-timeout 7200 --jobs 8
done
```

For each backbone, run `collect.py` on its bundle and read the
`syccl_algbw_gbps` column. See [Section 7](#7-turning-resimjson-into-algorithm-bandwidth).

`scripts/repro/fig10_backbone.sh` does the same and refuses to start with fewer than two
backbones; it reads `LLM_CCL_BACKBONES` (`a,b,c`) rather than the two variables above,
so set both forms or call the script directly.

This is the experiment most sensitive to *model version drift*: a hosted model name
that resolves to a newer checkpoint will not reproduce the paper's ranking. Report the
exact serving configuration you used. The legality result (33/33 verified) is
model-independent and should always hold.

### 6.5 Iterative improvement (Fig. 13a)

**What the paper claims.** Best-so-far evaluator score rises from 1.00× at
initialization to 13.53× after 40 iterations, averaged over 11 AllGather tasks.

The Fig. 9 driver records the search log for each case. Read the best-score
update events from that log:

```bash
B=runs/llm-ccl/h800_multirail/fig9-h800
grep -E "New best score" "$B"/cases/*/search/attempt-*/search.log
# (00:00:00) New best score: 74.45978142436599 at chain 0 ...
```

The shipped tool plots the initial score and successive improvements averaged
over AllGather cases. Its horizontal axis counts best-score updates. An exact
Fig. 13(a) curve by search iteration needs the original per-round records.

```bash
B=runs/llm-ccl/h800_multirail/fig9-h800
agent/.venv/bin/python scripts/repro/fig11a_curve.py "$B" \
  --output results/fig11a.csv --plot results/fig11a.png
```

If nothing beats the initial program the curve has a single point. `fig11a_iterative.sh`
treats that as a failure because it has no improvement events; set `LLM_CCL_ALLOW_FLAT=1` to keep it as an explicit no-improvement run.

### 6.6 Component ablation (Fig. 13b)

**What the paper claims.** Relative to the full system: at 1 KB every variant is
within 0.4 %; at 16 MB all but the profile-free variant match the full system's final
bandwidth, reached in batch 1 versus batches 14 / 6 / 7 for score-only, no
context-curation, and no-reflection; at 1 GB the variants reach 89.3 % (profile-free),
89.3 % (no reflection), 90.8 % (no context curation) and 64.4 % (score-only).

Each variant is one flag on the same search command:

| Paper variant | Flag |
| --- | --- |
| Full system | *(none)* |
| No profile feedback | `--disable-profile-data` |
| Score-only feedback | `--ablation-score-only-feedback` |
| No context curation | `--ablation-full-history` |
| No reflection | `--disable-reflection` |

```bash
for v in full no-profile score-only no-curation no-reflection; do
  case $v in
    full)          flags="";;
    no-profile)    flags="--disable-profile-data";;
    score-only)    flags="--ablation-score-only-feedback";;
    no-curation)   flags="--ablation-full-history";;
    no-reflection) flags="--disable-reflection";;
  esac
  ./llm-ccl.sh prepare h800_multirail --launch-id "abl-$v" \
    --case 32hosts-256gpu-allgather-1024B \
    --case 32hosts-256gpu-allgather-16777216B \
    --case 32hosts-256gpu-allgather-1073741824B
  ./llm-ccl.sh search runs/llm-ccl/h800_multirail/abl-$v \
    --model "$LLM_CCL_MODEL" --api-base "$LLM_CCL_API_BASE" --api-key "$LLM_CCL_API_KEY" \
    --max-generations 160 --k-candidates 4 --search-timeout 7200 --jobs 3 $flags
  ./llm-ccl.sh select runs/llm-ccl/h800_multirail/abl-$v
  ./llm-ccl.sh resim  runs/llm-ccl/h800_multirail/abl-$v
done
```

Run `collect.py` on each variant's bundle to write
`results/fig11b_<variant>.csv`; see [Section 7](#7-turning-resimjson-into-algorithm-bandwidth).

What the flags do, so you can check them against the paper:

* `--ablation-full-history` sizes the elite pool to `max_generations + 1`, accepts every
  non-duplicate batch winner (`--llm-elite-auto-accept`), and disables mid-search
  chain restarts — i.e. no LLM curation of the candidate pool.
* `--ablation-score-only-feedback` disables failure-pattern feedback, hides profile
  data (`SYCCL_EVALUATOR_SCORE_ONLY=1` keeps only `combined_score` and `validity`),
  and disables reflection.
* `--disable-profile-data` is the profile-free variant on its own; it also strips the
  profile documentation from the instruction file.

The lower-level switches (`--disable-failure-patterns`, `--llm-elite-auto-accept`,
`--restart-every-n N`) can be combined manually if you want to isolate a single
mechanism instead of reproducing the paper's four variants.

`--quick` keeps 16 MB and 1 GB, the two sizes the paper's ablation claims are about.
The `no-profile` and `score-only` variants need a FlowSim-rs built from this repository
(they pass `--no-profile`); `scripts/repro/fig11b_ablation.sh` checks for the flag first.

## 7. Turning `resim.json` into algorithm bandwidth

`collect.py` reports algorithm bandwidth (AlgBW) in decimal GB/s using the
SyCCL re-simulation of the selected schedule. The Fig. 9 exporter reports the
same metric in binary GiB/s.

```text
AlgBW [GB/s] = total_message_size [B] / Time [µs] / 1000
```

where `Time` is the `Time` field of `cases/<case>/resim/resim.json`, in microseconds;
the quotient is decimal GB/s. `total_message_size` is the **total collective payload**,
not the per-GPU share —
`config.json` stores `coll.byte = total_message_size / gpu_count`, so do not use
`coll.byte` as the numerator.

```bash
agent/.venv/bin/python - <<'EOF'
import json, glob
rows = []
for p in glob.glob("runs/llm-ccl/h800_multirail/fig9-h800/cases/*/resim/resim.json"):
    case = p.split("/cases/")[1].split("/")[0]
    total = int(case.rsplit("-", 1)[1].rstrip("B"))
    t = json.load(open(p))["Time"]
    rows.append((case, total, t, total / t / 1000))
for r in sorted(rows):
    print(f"{r[0]:42s} {r[2]:12.1f} us {r[3]:8.3f} GB/s")
EOF
```

`reports/report.csv` is a *state* report — it carries `resim_status` and the path to
`resim.json` but not the AlgBW value, because AlgBW depends on the message size and on
the SyCCL build. Compute it as above.

`collect.py` writes whatever it has and exits 2 only when **no** case produced a number;
a partial table is written with a warning and the missing rows left blank. Pass
`--strict` if any gap should fail the run. The one-click scripts stop with an error when a
figure has no usable case at all, so an empty table can no longer look like success.

Validated ranges for sanity checks (from the paper):

* 16 MB AllGather across the 256 → 16,384 GPU Clos sweep: 10.69–11.75 GB/s.
* Ring (NCCL-like) at 16 MB falls from 5.75 GB/s at 256 GPUs to 0.11 GB/s at 16,384.

At 1 KB the absolute numbers are tiny (latency-dominated) on both topologies; compare
across methods on the same machine and build, not across runs.

## 8. Reuse and troubleshooting

To reuse the workflow on new inputs, start with the H800 topology template
and `llm_ccl/projects/h800_multirail.py` from the paths in Section 9.
`./llm-ccl.sh projects` lists available projects.
`./llm-ccl.sh prepare <project> --case <case-id> --launch-id <name>` renders
one case and writes its topology, config, prompt and initial program.
You can call `search`, `select`, `resim`, and `report` separately for that bundle.
Each command supports `--help`. The native `ncclsim` baseline generator used by
Fig. 9(c)(d) expects eight GPUs per host.

If a search fails, inspect `search.log` for endpoint or simulator errors. The
endpoint must be reachable from inside the container. Run logs stay under
`runs/`, and tables and plots stay under `results/`.

## 9. Repository map

| Path | Contents |
| --- | --- |
| `Dockerfile` | Ubuntu 22.04 image with the Python environment and both simulators |
| `llm-ccl.sh` | entry point; runs `agent/scripts/llm-ccl/run.py` |
| `agent/scripts/llm-ccl/` | pipeline (`prepare`, `search`, `select`, `resim`, `report`, baselines, `time-to-beat`); stage-level CLI documentation in its `README.md` |
| `agent/scripts/llm-ccl/llm_ccl/projects/` | the H800 and V100 experiment matrices (`h800_multirail`, `v100_dgx2_clos*`) |
| `agent/datasets/syccl/scheme1_direct_events/templates/` | TopoDSL topologies, prompts, initial programs (`H800_multirail/`, `v100_dgx2_clos/`, …) |
| `agent/datasets/syccl/scheme1_direct_events/flow-sim-rs/` | FlowSim-rs crate, design and validation notes |
| `agent/syccl_agents/config_templates/` | SyCCL solve templates (`clos.json`, `multirail.json`) |
| `syccl/` | vendored SyCCL source (Apache-2.0) |
| `scripts/repro/` | H800 evaluation driver and additional experiment scripts |
| `artifact/` | Artifact Appendix source (`artifact-appendix.tex` + `standalone.tex`) |
| `experiments/` | input/output boundary; no generated results are tracked |

To add an experiment, drop a module in `llm_ccl/projects/` exporting `PROJECT`
(an `ExperimentSpec`); projects are auto-discovered and `./llm-ccl.sh projects` confirms
it loads.

---

## 10. Provenance and license

LLM-CCL builds on [SimpleTES](https://github.com/wq-will/SimpleTES),
Copyright (C) 2026 WILL. The LLM-CCL project adapted the upstream Python
search framework in 2026 for collective communication schedule generation.
LLM-CCL, including the modified framework, is licensed under the GNU Affero
General Public License, version 3 or later (`AGPL-3.0-or-later`). See
[`LICENSE`](LICENSE) and the retained upstream notice in
[`agent/LICENSE`](agent/LICENSE).

- **Local use:** You may run and modify the framework for local research.
- **Generated schedules and programs:** The AGPL applies to output only if
  the output itself constitutes a covered work under the license.
- **Redistribution:** If you distribute a modified framework, comply with the
  AGPL terms for licensing, notices, and Corresponding Source.
- **Network use:** If your modified framework supports remote interaction over
  a network, offer its Corresponding Source to all users interacting with it
  remotely at no charge, as specified in Section 13 of the AGPL.

The bundled SyCCL source is separately licensed under Apache-2.0. See
[`syccl/LICENSE`](syccl/LICENSE) and [`syccl/NOTICE`](syccl/NOTICE).
