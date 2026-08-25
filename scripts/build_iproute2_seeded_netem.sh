#!/usr/bin/env bash
set -euo pipefail

# Build a project-local tc with netem PRNG-seed support. The running kernel
# must expose TCA_NETEM_PRNG_SEED (Linux 6.9 or newer); the experiment runner
# performs a live isolated-veth probe before accepting formal measurements.

version="6.18.0"
archive="iproute2-${version}.tar.xz"
source_url="https://www.kernel.org/pub/linux/utils/net/iproute2/${archive}"
expected_sha256="6ba520e1975e4c50dc931eeae91ea37c198b8a173744885f8895b84325f9d456"
toolchain_root="${SACF_TOOLCHAIN_ROOT:-$HOME/research/toolchains}"
jobs="${JOBS:-$(getconf _NPROCESSORS_ONLN)}"

kernel_release="$(uname -r)"
kernel_version="${kernel_release%%-*}"
if [[ "$(printf '%s\n' "6.9" "$kernel_version" | sort -V | head -n1)" != "6.9" ]]; then
  printf 'ERROR: seeded netem requires Linux >= 6.9; running kernel is %s\n' "$kernel_release" >&2
  exit 2
fi

for command in curl sha256sum tar make gcc pkg-config; do
  if ! command -v "$command" >/dev/null 2>&1; then
    printf 'ERROR: required build command is unavailable: %s\n' "$command" >&2
    exit 3
  fi
done

mkdir -p "$toolchain_root"
cd "$toolchain_root"
curl --fail --location --proto '=https' --tlsv1.2 --output "$archive" "$source_url"
printf '%s  %s\n' "$expected_sha256" "$archive" | sha256sum --check --strict

rm -rf "iproute2-${version}"
tar --extract --file "$archive"
make --directory "iproute2-${version}" --jobs "$jobs"

tc_binary="$toolchain_root/iproute2-${version}/tc/tc"
tc_sha256="$(sha256sum "$tc_binary" | awk '{print $1}')"
"$tc_binary" -V
printf 'tc_binary=%s\n' "$tc_binary"
printf 'tc_sha256=%s\n' "$tc_sha256"
printf 'Use for experiments: export SACF_TC_BINARY=%q\n' "$tc_binary"
