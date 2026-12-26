#!/usr/bin/env bash
# Install the library, then build and run a program that finds it with find_package.
# usage: check_installed_package.sh cmake build-directory configuration [cmake options...] -- mpirun [args...]
set -euo pipefail

cmake=$1
build=$2
config=$3
shift 3
options=()
while [[ "$1" != "--" ]]; do
  options+=("$1")
  shift
done
shift

source="$(cd "$(dirname "$0")" && pwd)/installed"
workdir="$(mktemp -d "${TMPDIR:-/tmp}/pargemslr-installed.XXXXXX")"
trap 'rm -rf "${workdir}"' EXIT

# installing by component leaves the install_manifest.txt of an earlier installation alone
env -u DESTDIR "${cmake}" --install "${build}" --config "${config}" --prefix "${workdir}/prefix" \
  --component Unspecified
package="$(find "${workdir}/prefix" -name ParGeMSLRConfig.cmake)"
"${cmake}" -S "${source}" -B "${workdir}/build" "${options[@]}" \
  -DCMAKE_BUILD_TYPE="${config}" -DParGeMSLR_DIR="$(dirname "${package}")"
"${cmake}" --build "${workdir}/build" --config "${config}"
"$@" "${workdir}/build/use_installed"
