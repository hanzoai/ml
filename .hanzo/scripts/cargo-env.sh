# shellcheck shell=bash
# Sourced by every job step that runs cargo. All locked git dependencies are
# public, so cargo fetches over https with the git CLI and no inherited
# workstation rewrite or ssh agent. The config is private to the job and is
# removed with it; the runner's own ~/.gitconfig is never written.
# Factory host steps run non-interactive Bash, so rustup's bin directory
# may be missing from PATH. Prefer the runner's existing toolchain.
if ! command -v cargo >/dev/null || ! command -v rustc >/dev/null; then
  export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi
# A bare executor needs a toolchain of its own. Keep it inside the job,
# without modifying the runner's default toolchain or shell profiles.
if ! command -v cargo >/dev/null || ! command -v rustc >/dev/null; then
  rust_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/hanzo-ml-rust.XXXXXX")
  trap 'rm -rf -- "$rust_dir"' EXIT
  export CARGO_HOME="$rust_dir/cargo" RUSTUP_HOME="$rust_dir/rustup"
  arch=$(uname -m)
  case "$arch" in
    aarch64) digest=15f6e4ce9f583b929c996c91562bad6d4454f3281de858b02cdfdef615fac433 ;;
    x86_64)  digest=dda7234360b7f578ca8b0ddcb80145646fa61a67c1720a5abc7051b35c9fcb71 ;;
    *) echo "No pinned Rust installer for $arch" >&2; exit 1 ;;
  esac
  curl --proto '=https' --tlsv1.2 -fsSL --retry 3 \
    "https://static.rust-lang.org/rustup/archive/1.29.1/$arch-unknown-linux-gnu/rustup-init" \
    -o "$rust_dir/rustup-init"
  echo "$digest  $rust_dir/rustup-init" | sha256sum -c -
  chmod +x "$rust_dir/rustup-init"
  "$rust_dir/rustup-init" -y --profile minimal --default-toolchain stable --no-modify-path
  export PATH="$CARGO_HOME/bin:$PATH"
fi
cargo --version
rustc --version
cfg=$(mktemp "${RUNNER_TEMP:-/tmp}/hanzo-node-git.XXXXXX")
export GIT_CONFIG_GLOBAL="$cfg" GIT_CONFIG_NOSYSTEM=1
export CARGO_NET_GIT_FETCH_WITH_CLI=true GIT_TERMINAL_PROMPT=0
# No host compile cache in release builds. The runner exports RUSTC_WRAPPER and
# ~/.cargo/config.toml names rustc-wrapper; a workflow-level empty value does
# not survive the runner's env merge, so it is cleared here, in the shell that
# runs cargo. An empty CARGO_BUILD_RUSTC_WRAPPER overrides the config file.
export RUSTC_WRAPPER="" CARGO_BUILD_RUSTC_WRAPPER=""
git config --global --add url.https://github.com/.insteadOf ssh://git@github.com/
git config --global --add url.https://github.com/.insteadOf git@github.com:
