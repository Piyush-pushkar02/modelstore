#!/usr/bin/env bash
# Build modelstore release binaries for one or more systems into dist/.
# Usage: ./build.sh [native|macos-arm64|macos-x86_64|linux-x86_64|linux-arm64|windows-x86_64|all]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST="$ROOT/dist"
BIN_NAME="modelstore"

if [ -t 2 ]; then
  RED=$'\033[31m'; YEL=$'\033[33m'; GRN=$'\033[32m'; BLD=$'\033[1m'; RST=$'\033[0m'
else
  RED=""; YEL=""; GRN=""; BLD=""; RST=""
fi

info() { printf '%s\n' "$*" >&2; }
step() { printf '%s==>%s %s\n' "$BLD" "$RST" "$*" >&2; }
warn() { printf '%swarning:%s %s\n' "$YEL" "$RST" "$*" >&2; }
err()  { printf '%serror:%s %s\n' "$RED" "$RST" "$*" >&2; }
die()  { err "$*"; exit 1; }

usage() {
  cat <<USAGE
Usage: ./build.sh [CHOICE]

Builds a release binary of ${BIN_NAME} and copies it to dist/.

With no CHOICE on a terminal, a menu asks which system to build for.
With no CHOICE and no terminal on stdin, the native build runs (input is
never read from a pipe, so 'printf 3 | ./build.sh' builds native).

CHOICE:
  native            this machine (cargo build --release)
  macos-arm64       macOS Apple Silicon   (aarch64-apple-darwin)
  macos-x86_64      macOS Intel           (x86_64-apple-darwin)
  linux-x86_64      Linux x86_64, static  (x86_64-unknown-linux-musl)
  linux-arm64       Linux ARM64, static   (aarch64-unknown-linux-musl)
  windows-x86_64    Windows x86_64        (x86_64-pc-windows-gnu)
  all               every target above (macOS targets fail on Linux hosts)

Options:
  -h, --help        show this help

Cross builds use cargo-zigbuild (zig is the C cross-compiler, needed by the
'ring' crate). macOS binaries can only be built on macOS (Apple SDK).
Missing prerequisites are reported with the exact install command; they are
only installed after you answer y, and never without a terminal.
Honours CARGO_TARGET_DIR. Exit codes: 0 ok, 1 build/prereq failure, 2 bad usage.
USAGE
}

# key|triple|dist suffix|label
TARGETS=(
  "macos-arm64|aarch64-apple-darwin|macos-arm64|macOS Apple Silicon"
  "macos-x86_64|x86_64-apple-darwin|macos-x86_64|macOS Intel"
  "linux-x86_64|x86_64-unknown-linux-musl|linux-x86_64|Linux x86_64 (static)"
  "linux-arm64|aarch64-unknown-linux-musl|linux-arm64|Linux ARM64 (static)"
  "windows-x86_64|x86_64-pc-windows-gnu|windows-x86_64|Windows x86_64"
)

INTERACTIVE=0
[ -t 0 ] && INTERACTIVE=1

HOST_OS="$(uname -s)"
case "$HOST_OS" in
  Darwin) HOST_KIND=macos ;;
  Linux)  HOST_KIND=linux ;;
  *) die "unsupported host OS '$HOST_OS'; on Windows use build.ps1" ;;
esac

# ---- prerequisites -------------------------------------------------------

# ask "question" -> 0 if the user answered y/Y. Never true without a terminal.
ask() {
  [ "$INTERACTIVE" -eq 1 ] || return 1
  local reply=""
  printf '%s [y/N] ' "$1" >&2
  read -r reply || return 1
  case "$reply" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}

# Make rustup's toolchain win over e.g. Homebrew's cargo/rustc, in this process only.
setup_toolchain() {
  # shellcheck disable=SC1091
  if ! command -v cargo >/dev/null 2>&1 && [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi
  if command -v rustup >/dev/null 2>&1; then
    local rc cg
    rc="$(rustup which rustc 2>/dev/null)" || rc=""
    cg="$(rustup which cargo 2>/dev/null)" || cg=""
    if [ -n "$rc" ] && [ -n "$cg" ]; then
      RUSTC="$rc"; export RUSTC
      PATH="$(dirname "$cg"):$PATH"; export PATH
    fi
  fi
}

# need_or_fail "what is missing" "install command" [auto-installable: 1/0]
# Returns 0 when the tool was installed, 1 otherwise (after printing the command).
offer_install() {
  local what="$1" cmd="$2" auto="${3:-1}"
  err "missing prerequisite: $what"
  info "  install with:  $cmd"
  if [ "$auto" -eq 1 ] && ask "Run it now?"; then
    if bash -c "$cmd" >&2; then return 0; fi
    err "install command failed"
    return 1
  fi
  if [ "$INTERACTIVE" -eq 0 ]; then
    info "  (non-interactive: not installing; run the command above and retry)"
  fi
  return 1
}

ensure_rust() {
  if ! command -v cargo >/dev/null 2>&1; then
    offer_install "Rust toolchain (cargo)" \
      "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y" || return 1
    # shellcheck disable=SC1091
    [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
  fi
  setup_toolchain
  command -v cargo >/dev/null 2>&1 || { err "cargo still not found on PATH"; return 1; }
}

# Is the std library for $1 installed in the active toolchain?
target_installed() {
  local sysroot
  sysroot="$(rustc --print sysroot)"
  [ -d "$sysroot/lib/rustlib/$1/lib" ]
}

ensure_target() {
  local triple="$1" host
  host="$(rustc -vV | sed -n 's/^host: //p')"
  [ "$triple" = "$host" ] && return 0
  target_installed "$triple" && return 0
  if command -v rustup >/dev/null 2>&1; then
    offer_install "Rust target $triple" "rustup target add $triple" || return 1
    target_installed "$triple" || { err "target $triple still not installed"; return 1; }
  else
    err "Rust target $triple is not installed and rustup was not found."
    info "  Install rustup (https://rustup.rs), then run:  rustup target add $triple"
    return 1
  fi
}

ensure_zigbuild() {
  if ! command -v zig >/dev/null 2>&1; then
    if [ "$HOST_KIND" = macos ]; then
      if command -v brew >/dev/null 2>&1; then
        offer_install "zig (C cross-compiler)" "brew install zig" || return 1
      else
        offer_install "zig (C cross-compiler)" "install Homebrew (https://brew.sh) then: brew install zig, or download from https://ziglang.org/download/" 0 || return 1
      fi
    else
      offer_install "zig (C cross-compiler)" "install zig with your package manager (e.g. snap install zig --classic --beta) or from https://ziglang.org/download/ and put it on PATH" 0 || return 1
    fi
    command -v zig >/dev/null 2>&1 || { err "zig still not found on PATH"; return 1; }
  fi
  if ! cargo zigbuild --help >/dev/null 2>&1; then
    offer_install "cargo-zigbuild" "cargo install --locked cargo-zigbuild" || return 1
    cargo zigbuild --help >/dev/null 2>&1 || { err "cargo-zigbuild still not available"; return 1; }
  fi
}

# ---- building ------------------------------------------------------------

human_size() {
  awk -v b="$1" 'BEGIN{ split("B KiB MiB GiB",u," "); i=1; while (b>=1024 && i<4){b/=1024;i++} printf "%.1f %s", b, u[i] }'
}

target_dir() { printf '%s' "${CARGO_TARGET_DIR:-$ROOT/target}"; }

host_triple() { rustc -vV | sed -n 's/^host: //p'; }

# Suffix for dist/ file name derived from a triple.
suffix_for_triple() {
  case "$1" in
    aarch64-apple-darwin)        echo macos-arm64 ;;
    x86_64-apple-darwin)         echo macos-x86_64 ;;
    x86_64-unknown-linux-*)      echo linux-x86_64 ;;
    aarch64-unknown-linux-*)     echo linux-arm64 ;;
    x86_64-pc-windows-*)         echo windows-x86_64 ;;
    *)                           echo "${1}" ;;
  esac
}

finish() { # finish <built binary> <dist name>
  local src="$1" name="$2" out size
  [ -f "$src" ] || { err "build finished but $src does not exist"; return 1; }
  mkdir -p "$DIST"
  out="$DIST/$name"
  cp -f "$src" "$out"
  chmod +x "$out" 2>/dev/null || true
  size="$(wc -c <"$out" | tr -d ' ')"
  info "${GRN}built${RST} $out ($(human_size "$size"))"
  if command -v file >/dev/null 2>&1; then file "$out" >&2 || true; fi
}

# build_native
build_native() {
  step "Building native release"
  ensure_rust || return 1
  local triple name
  triple="$(host_triple)"
  name="$BIN_NAME-$(suffix_for_triple "$triple")"
  case "$triple" in *windows*) name="$name.exe" ;; esac
  ( cd "$ROOT" && cargo build --release ) >&2 || { err "cargo build failed"; return 1; }
  local exe="$BIN_NAME"; case "$triple" in *windows*) exe="$BIN_NAME.exe" ;; esac
  finish "$(target_dir)/release/$exe" "$name"
}

# build_target key triple suffix label
build_target() {
  local key="$1" triple="$2" suffix="$3" label="$4"
  step "Building $label ($triple)"

  case "$triple" in
    *-apple-darwin)
      if [ "$HOST_KIND" != macos ]; then
        err "$label cannot be built on $HOST_OS: it needs the Apple SDK, which only exists on macOS. Build it on a Mac."
        return 1
      fi ;;
  esac

  ensure_rust || return 1
  ensure_target "$triple" || return 1

  local host exe="$BIN_NAME" name="$BIN_NAME-$suffix"
  case "$triple" in *windows*) exe="$BIN_NAME.exe"; name="$name.exe" ;; esac
  host="$(host_triple)"

  if [ "$triple" = "$host" ]; then
    ( cd "$ROOT" && cargo build --release ) >&2 || { err "cargo build failed"; return 1; }
    finish "$(target_dir)/release/$exe" "$name"
    return
  fi

  case "$triple" in
    *-apple-darwin)
      # macOS to the other macOS arch: the Apple SDK targets both, so plain cargo works.
      if ( cd "$ROOT" && cargo build --release --target "$triple" ) >&2; then
        finish "$(target_dir)/$triple/release/$exe" "$name"
        return
      fi
      warn "plain cargo build failed for $triple; retrying with cargo-zigbuild"
      ;;
  esac

  ensure_zigbuild || return 1
  ( cd "$ROOT" && cargo zigbuild --release --target "$triple" ) >&2 || { err "cargo zigbuild failed for $triple"; return 1; }
  finish "$(target_dir)/$triple/release/$exe" "$name"
}

build_key() {
  local entry key triple suffix label
  for entry in "${TARGETS[@]}"; do
    IFS='|' read -r key triple suffix label <<<"$entry"
    if [ "$key" = "$1" ]; then build_target "$key" "$triple" "$suffix" "$label"; return; fi
  done
  err "unknown target '$1'"; return 1
}

build_all() {
  local entry key rc=0 failed=() ok=()
  for entry in "${TARGETS[@]}"; do
    key="${entry%%|*}"
    if build_key "$key"; then ok+=("$key"); else failed+=("$key"); rc=1; fi
  done
  info ""
  [ "${#ok[@]}" -gt 0 ] && info "succeeded: ${ok[*]}"
  [ "${#failed[@]}" -gt 0 ] && err "failed: ${failed[*]}"
  return "$rc"
}

# ---- menu ----------------------------------------------------------------

menu() {
  local choice=""
  {
    echo "Build ${BIN_NAME} for which system?"
    echo "  0) This machine (native)  [default]"
    echo "  1) macOS Apple Silicon   (aarch64-apple-darwin)"
    echo "  2) macOS Intel           (x86_64-apple-darwin)"
    echo "  3) Linux x86_64          (x86_64-unknown-linux-musl, static)"
    echo "  4) Linux ARM64           (aarch64-unknown-linux-musl, static)"
    echo "  5) Windows x86_64        (x86_64-pc-windows-gnu)"
    echo "  6) All of the above"
    echo "  q) Quit"
  } >&2
  printf 'Choice [0]: ' >&2
  read -r choice || choice=""
  case "${choice:-0}" in
    0) echo native ;;
    1) echo macos-arm64 ;;
    2) echo macos-x86_64 ;;
    3) echo linux-x86_64 ;;
    4) echo linux-arm64 ;;
    5) echo windows-x86_64 ;;
    6) echo all ;;
    q|Q) echo quit ;;
    *) err "invalid choice '$choice'"; echo invalid ;;
  esac
}

# ---- main ----------------------------------------------------------------

main() {
  local choice=""
  if [ "$#" -gt 1 ]; then usage >&2; exit 2; fi
  if [ "$#" -eq 1 ]; then
    case "$1" in
      -h|--help) usage; exit 0 ;;
      native|macos-arm64|macos-x86_64|linux-x86_64|linux-arm64|windows-x86_64|all) choice="$1" ;;
      *) err "unknown argument '$1'"; usage >&2; exit 2 ;;
    esac
  elif [ "$INTERACTIVE" -eq 1 ]; then
    choice="$(menu)"
    case "$choice" in quit) exit 0 ;; invalid) exit 2 ;; esac
  else
    info "stdin is not a terminal and no argument given: building native"
    choice=native
  fi

  cd "$ROOT"
  [ -f Cargo.toml ] || die "Cargo.toml not found in $ROOT"

  case "$choice" in
    native) build_native ;;
    all)    build_all ;;
    *)      build_key "$choice" ;;
  esac
}

main "$@"
