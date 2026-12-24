#!/usr/bin/env bash
# Download ParMETIS 4.0.3 and build it with 64-bit integers in ParGeMSLR/parmetis,
# where CMake looks for it with -DPARGEMSLR_ENABLE_PARMETIS=ON.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -e parmetis ]]; then
  echo "$PWD/parmetis exists already" >&2
  exit 1
fi

tmp="$(mktemp -d "${PWD}/parmetis-build.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
git clone --depth 1 https://github.com/Hitenze/metis_mirror "${tmp}/mirror"
tar -xzf "${tmp}/mirror/parmetis-4.0.3.tar.gz" -C "${tmp}"
patch "${tmp}/parmetis-4.0.3/metis/include/metis.h" metis.patch
mv "${tmp}/parmetis-4.0.3" parmetis

cd parmetis
# ParMETIS asks for a CMake version that CMake 4 no longer supports
export CMAKE_POLICY_VERSION_MINIMUM=3.5
make config cc="${MPICC:-mpicc}" cxx="${MPICXX:-mpicxx}"
make -j "$(getconf _NPROCESSORS_ONLN)"
