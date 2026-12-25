#!/usr/bin/env bash
# The driver must report files that it cannot read and an error of the solver, and stop with an error on all ranks.
# usage: check_driver_errors.sh inputs matrix -- command [args...]
set -euo pipefail

inputs=$(realpath "$1")
matrix=$(realpath "$2")
shift 3

workdir="$(mktemp -d "${TMPDIR:-/tmp}/pargemslr-errors.XXXXXX")"
trap 'rm -rf "${workdir}"' EXIT
cd "${workdir}"
cp "${inputs}" inputs

header='%%MatrixMarket matrix coordinate real general'
head -n 100 "${matrix}" > truncated.mtx
echo "not a matrix" > text.mtx
: > empty.mtx
printf '%s\n3 3 3\n1 1 2\n2 9 2\n3 3 2\n' "${header}" > index.mtx
printf '%s\n4 6 4\n1 1 2\n2 2 2\n3 3 2\n4 5 1\n' "${header}" > rectangular.mtx
printf '%s\n900 1 2\n1 1 1\n901 1 1\n' "${header}" > range.mtx
printf '%s\n0 0 0\n' "${header}" > size0.mtx
printf '%s\n5 1 2\n1 1 1\n5 1 1\n' "${header}" > short.mtx

failures=0
# check name message, "none" if the run must work
check() {
  local status=0
  cp matfile matfile_real
  cp matfile matfile_complex
  "${command[@]}" > output 2>&1 || status=$?
  if [[ "$2" == "none" ]]; then
    [[ ${status} -eq 0 ]] && return 0
  elif [[ ${status} -ne 0 ]] && grep -q "$2" output && ! grep -qiE 'signal|assert|sanitizer|runtime error' output; then
    return 0
  fi
  echo "FAIL $1: exit code ${status}"
  cat output
  failures=1
}
command=("$@")

printf '1\n%s\n0 .\n' "${matrix}" > matfile
check "good matrix" none
for name in missing truncated text empty index rectangular size0; do
  printf '1\n%s.mtx\n0 .\n' "${name}" > matfile
  check "${name} matrix" "Error reading matrix file ${name}.mtx"
done
for name in missing truncated text empty short range; do
  printf '1\n%s\n1 %s.mtx\n' "${matrix}" "${name}" > matfile
  check "${name} right-hand side" "Error reading vector file ${name}.mtx"
done
printf '2\n%s\n0 .\nmissing.mtx\n0 .\n' "${matrix}" > matfile
check "missing second matrix" "Error reading matrix file missing.mtx"
printf '2\n%s\n' "${matrix}" > matfile
check "incomplete matfile" "Matrix file error"
# the Krylov basis is too large
awk '/ kdim  *=/ { $1 = " 50000 " } { print }' "${inputs}" > inputs
printf '1\n%s\n0 .\n' "${matrix}" > matfile
check "failed solve" "Solver failed with error code"
# the option files
sed "4s/.*/wrong/" "${inputs}" > inputs
check "wrong option line" "Error in inputs format at line 4"
check "wrong option line" "Reading setup file failed with error code"
rm inputs
check "missing options" "Reading setup file failed with error code"

exit ${failures}
