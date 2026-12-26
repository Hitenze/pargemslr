#!/usr/bin/env bash
# -rand_perturb must change a grid problem with a shift, and leave one without a shift as it is.
# usage: check_rand_perturb.sh inputs -- mpirun [args...] driver
set -euo pipefail

inputs=$(realpath "$1")
shift 2

workdir="$(mktemp -d "${TMPDIR:-/tmp}/pargemslr-perturb.XXXXXX")"
trap 'rm -rf "${workdir}"' EXIT
cd "${workdir}"
cp "${inputs}" inputs

# usage: residuals output problem [options...], writes the residual norms of all iterations
residuals() {
  local output=$1 problem=$2
  shift 2
  printf '1\n8 8 8 %s\n' "${problem}" | tee lapfile_real > lapfile_complex
  if ! "${command[@]}" "$@" > log 2>&1; then
    cat log
    exit 1
  fi
  grep -E '^ +[0-9]+ +[0-9.]+e[-+][0-9]+ +[0-9.]+e' log > "${output}"
}

command=("$@")
case "$*" in
  *gemslrz*) shifted="0.3 0.4 0.0 0.1 0.1 0.0 0.0 0.0" plain="0.0 0.0 0.0 0.1 0.1 0.0 0.0 0.0" ;;
  *) shifted="0.5 0.1 0.1 0.0" plain="0.0 0.1 0.1 0.0" ;;
esac

residuals shifted "${shifted}"
residuals shifted_perturbed "${shifted}" -rand_perturb
residuals plain "${plain}"
residuals plain_perturbed "${plain}" -rand_perturb

if cmp -s shifted shifted_perturbed; then
  echo "FAIL -rand_perturb has no effect"
  exit 1
fi
if ! diff plain plain_perturbed; then
  echo "FAIL -rand_perturb changes a problem without a shift"
  exit 1
fi
