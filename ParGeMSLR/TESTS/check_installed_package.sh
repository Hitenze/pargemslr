#!/usr/bin/env bash
# Install the library, then build and run a program that finds it with find_package.
# usage: check_installed_package.sh cmake build-directory [cmake options...] -- mpirun [args...]
set -euo pipefail

cmake=$1
build=$2
shift 2
options=()
while [[ "$1" != "--" ]]; do
  options+=("$1")
  shift
done
shift

source="$(cd "$(dirname "$0")" && pwd)/installed"
workdir="$(mktemp -d "${TMPDIR:-/tmp}/pargemslr-installed.XXXXXX")"
trap 'rm -rf "${workdir}"' EXIT

"${cmake}" --install "${build}" --prefix "${workdir}/prefix"
"${cmake}" -S "${source}" -B "${workdir}/build" "${options[@]}" \
  -DParGeMSLR_ROOT="${workdir}/prefix"
"${cmake}" --build "${workdir}/build"
"$@" "${workdir}/build/use_installed"
