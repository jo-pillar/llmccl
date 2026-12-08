#!/usr/bin/env bash
# Install Rust and uv, sync the Python environment, and build FlowSim-rs.
set -euo pipefail

repo_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

rust_version=1.91.1
uv_version=0.9.11
uv_bin_dir="$repo_root/.artifact-tools/bin"
flow_sim_dir="$repo_root/agent/datasets/syccl/scheme1_direct_events/flow-sim-rs"

for tool in curl cc; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    printf 'Missing %s. Install curl, CA certificates, and a C compiler and linker, or use the Dockerfile.\n' "$tool" >&2
    exit 1
  fi
done

export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain "$rust_version" --no-modify-path
elif ! rustup run "$rust_version" cargo --version >/dev/null 2>&1; then
  rustup toolchain install "$rust_version" --profile minimal --no-self-update
fi

installed_uv="$("$uv_bin_dir/uv" --version 2>/dev/null || true)"
if [[ "$installed_uv" != "uv $uv_version" && "$installed_uv" != "uv $uv_version "* ]]; then
  curl --proto '=https' --tlsv1.2 -fsSL \
    "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-installer.sh" \
    | UV_UNMANAGED_INSTALL="$uv_bin_dir" sh
fi

UV_PROJECT_ENVIRONMENT="$repo_root/agent/.venv" \
  "$uv_bin_dir/uv" sync --frozen --directory agent
rustup run "$rust_version" cargo build --release --locked \
  --manifest-path "$flow_sim_dir/Cargo.toml" --target-dir "$flow_sim_dir/target"

printf 'Python environment and FlowSim-rs are ready.\n'
