#!/usr/bin/env bash
# When one or all ranks cannot read the options, the driver must stop with an error on all of them.
# A note in place of the optional last line is ignored with one message, a file that ends early is no error.
# usage: check_driver_inputs.sh inputs matrix -- mpirun [args...] driver
set -euo pipefail

inputs=$(realpath "$1")
matrix=$(realpath "$2")
shift 3

workdir="$(mktemp -d "${TMPDIR:-/tmp}/pargemslr-inputs.XXXXXX")"
trap 'rm -rf "${workdir}"' EXIT
cd "${workdir}"
mkdir good missing damaged all note short
printf '1\n%s\n0 .\n' "${matrix}" | tee good/matfile_real > good/matfile_complex
printf '1\n8 8 8 0.0 0.1 0.1 0.1\n' > good/lapfile_real
printf '1\n8 8 8 0.0 0.0 0.1 0.0 0.1 0.0 0.1 0.0\n' > good/lapfile_complex
cp good/* missing
cp good/* damaged
cp good/* note
cp good/* all
cp good/* short
cp "${inputs}" good/inputs
echo "wrong" > damaged/inputs
sed "10s/.*/wrong/" "${inputs}" > all/inputs
sed -n "1,32p" "${inputs}" > short/inputs
{ sed '$d' "${inputs}"; echo "tuned in 2023"; } > note/inputs

# each rank runs in the directory of its own
cat > run.sh <<'EOF'
#!/bin/sh
dir=$1
shift
[ "${dir}" = note ] || [ "${dir}" = all ] || [ "${dir}" = short ] || [ "${OMPI_COMM_WORLD_RANK:-${PMI_RANK}}" = 1 ] || dir=good
cd "${dir}" && exec "$@"
EOF
chmod +x run.sh

failures=0
driver="${!#}"
launcher=("${@:1:$#-1}")
for dir in good missing damaged all note short; do
  status=0
  "${launcher[@]}" ./run.sh "${dir}" "${driver}" > output 2>&1 || status=$?
  if [[ "${dir}" == good || "${dir}" == short ]]; then
    [[ ${status} -eq 0 ]] && continue
  elif [[ "${dir}" == note ]]; then
    [[ ${status} -eq 0 && $(grep -c "is not an option, ignored" output) -eq 1 ]] && continue
  elif [[ ${status} -ne 0 ]] && grep -qi "setup file.*\(error\|failed\)" output && ! grep -qiE 'signal|assert|sanitizer|runtime error' output; then
    continue
  fi
  echo "FAIL ${dir} options: exit code ${status}"
  cat output
  failures=1
done

exit ${failures}
