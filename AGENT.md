# Repository guide

This is the LLM-CCL paper code artifact. Start with `README.md` for build and
run instructions and `docs/OPEN_SOURCE_MIGRATION.md` for the release boundary.

- `agent/` contains the SimpleTES runtime, SyCCL TopoDSL renderer, and the
  LLM-CCL pipeline at `agent/scripts/llm-ccl/run.py`.
- `agent/datasets/syccl/scheme1_direct_events/flow-sim-rs/` contains the Rust
  simulator. Keep this crate in place.
- `syccl/` is an Apache-2.0 submodule pinned to the public fork. Follow its
  own `AGENTS.md` and README when changing SyCCL internals.
- `agent/scripts/llm-ccl/llm_ccl/projects/` holds local experiment matrices;
  generated bundles belong in ignored `runs/`.
- `ccl-paper/` is temporary context for the author to remove manually.

Use `uv` for the agent Python environment and `cargo` for FlowSim-rs. Preserve
existing user changes and ignored historical runs. Never commit local
`env.toml`, generated candidate configs/sketches, or model credentials. Do not
rewrite Git history as part of this migration.
