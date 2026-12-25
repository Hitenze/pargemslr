#!/usr/bin/env bash
# Solve the same problem with different numbers of ranks and threads and compare the solutions.
# A case is <ranks>x<threads>, a "g" at the end adds -gpu. In the command @RANKS@ and @THREADS@ are
# replaced. All cases are compared with the first one, and with the one before if it is the same case.
set -euo pipefail

if [[ $# -lt 4 || "$3" != "--" ]]; then
  echo "usage: $0 name \"case case ...\" -- command [args...]" >&2
  exit 2
fi

name=$1
read -r -a cases <<< "$2"
shift 3

dir="$(mktemp -d "${TMPDIR:-/tmp}/pargemslr-compare.XXXXXX")"
trap 'rm -rf "${dir}"' EXIT

# compare label file file relative-tolerance maximum-tolerance
compare() {
  awk -v label="$1" -v tol="$4" -v maxtol="$5" '
    $1 !~ /^[-+]?(([0-9]+([.][0-9]*)?)|([.][0-9]+))([eE][-+]?[0-9]+)?$/ {
      printf "%s: line %d of %s is not a finite number: %s\n", label, FNR, FILENAME, $1 > "/dev/stderr";
      bad = 1; exit 1;
    }
    FILENAME == ARGV[1] { x[++n] = $1; norm += $1 * $1; next }
    { d = $1 - x[++m]; diff += d * d; if (d < 0) d = -d; if (d > max) max = d }
    END {
      if (bad) exit 1;
      if (n == 0 || m != n) {
        printf "%s: %d and %d values\n", label, n, m > "/dev/stderr"; exit 1;
      }
      rel = sqrt(diff / (norm > 0 ? norm : 1));
      printf "%s: relative difference %.3g, largest %.3g\n", label, rel, max;
      if (rel > tol + 0 || max > maxtol + 0) {
        printf "%s: the solutions differ, tolerances %s and %s\n", label, tol, maxtol > "/dev/stderr"; exit 1;
      }
    }' "$2" "$3"
}

for i in "${!cases[@]}"; do
  c=${cases[$i]}
  ranks=${c%%x*}
  threads=${c#*x}
  threads=${threads%g}
  cmd=("${@//@RANKS@/${ranks}}")
  cmd=("${cmd[@]//@THREADS@/${threads}}" -writesol "${dir}/x${i}_")
  if [[ "${c}" == *g ]]; then
    cmd+=(-gpu)
  fi

  if ! OMP_NUM_THREADS="${threads}" "${cmd[@]}" > "${dir}/log" 2>&1; then
    cat "${dir}/log"
    echo "${name} ${c}: the driver failed" >&2
    exit 1
  fi
  its[i]="$(awk '/Number of iterations:/ { its = $NF } END { print its }' "${dir}/log")"
  if [[ ! "${its[i]}" =~ ^[0-9]+$ ]]; then
    cat "${dir}/log"
    echo "${name} ${c}: no iteration count" >&2
    exit 1
  fi
  # one file per rank
  cat "${dir}/x${i}_"* > "${dir}/x${i}"
  rm "${dir}/x${i}_"*

  # the partition depends on the ranks, so allow one iteration more or less
  if (( its[i] > its[0] + 1 || its[i] < its[0] - 1 )); then
    echo "${name} ${c}: ${its[i]} iterations, ${its[0]} in ${cases[0]}" >&2
    exit 1
  fi
  if (( i > 0 )); then
    if [[ "${c}" == "${cases[i-1]}" ]]; then
      if (( its[i] != its[i-1] )); then
        echo "${name} ${c}: ${its[i-1]} and ${its[i]} iterations in two runs" >&2
        exit 1
      fi
      compare "${c} again" "${dir}/x$((i-1))" "${dir}/x${i}" 1e-12 1e-12
    fi
    compare "${c} and ${cases[0]}" "${dir}/x0" "${dir}/x${i}" 1e-10 5e-10
  fi
done
echo "${name} passed, iterations: ${its[*]}"
