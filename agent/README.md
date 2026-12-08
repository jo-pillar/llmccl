# LLM-CCL Python runtime

This tree contains the adapted [SimpleTES](https://github.com/wq-will/SimpleTES) engine and the SyCCL-specific search,
TopoDSL, and configuration renderer. The public experiment entry point is
`scripts/llm-ccl/run.py`; the lower-level `scripts/run_syccl_simpletes.py`
assembles a single TopoDSL task for the engine in `main.py`.

Install dependencies with `uv sync` in this directory. Follow the root
`README.md` for a tested offline preparation example, SyCCL/FlowSim-rs build
prerequisites, and a model-backed experiment. Local model settings for the
lower-level runner can start from `env.toml.example`; do not commit `env.toml`.

For an offline single-task dry-run from the repository root:

```bash
TOPODSL=agent/datasets/syccl/scheme1_direct_events/templates/v100_dgx2_clos/clos_topo.py \
  agent/.venv/bin/python agent/scripts/run_syccl_simpletes.py \
  --init-program agent/datasets/syccl/scheme1_direct_events/templates/v100_dgx2_clos/clos_program.py \
  --instruction agent/datasets/syccl/scheme1_direct_events/templates/v100_dgx2_clos/prompt_template.txt \
  --env-toml agent/env.toml.example --dry-run
```

Its generated task files go under ignored `runs/simpletes/` by default.

SimpleTES is Copyright (C) 2026 WILL. The LLM-CCL project modified the
framework in 2026 for collective communication schedule generation. This
adaptation is licensed under `AGPL-3.0-or-later`; see [`LICENSE`](LICENSE) for
the original notice and full terms. The bundled SyCCL source is separately
licensed under Apache-2.0; see [`../syccl/LICENSE`](../syccl/LICENSE).
