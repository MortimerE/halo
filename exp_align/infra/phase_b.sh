#!/usr/bin/env bash
# From halo-private. Each study has its own detached app, supervisor and output directory.
set -euo pipefail
if [[ ! -f exp_align/data/harness_study.py || ! -f exp_align/infra/launch_sgo.py ]]; then
  echo "Run from halo-private." >&2
  exit 2
fi
if [[ $# -gt 2 || ! ${1:-both} =~ ^(both|choice|loop|m5|examples|grounding|m6|q3|q35|q35think|m7|tail35|access3|access35|confirm-q(3|35)-(typed|plain)(-[ab])?)$ || ( $# -eq 2 && $2 != --execute ) ]]; then
  echo "Usage: bash exp_align/infra/phase_b.sh [m7|tail35|access3|access35|confirm-q{3,35}-{typed,plain}[-a|-b]|m6|q3|q35|q35think|m5|examples|grounding|both|choice|loop] [--execute]" >&2
  exit 2
fi
version=m4
case ${1:-both} in
  m7) version=m7; suites=(tail35 access3 access35) ;;
  tail35|access3|access35) version=m7; suites=("$1") ;;
  confirm-*-a|confirm-*-b) version=m7; suites=("$1") ;;
  confirm-*) version=m7; suites=("$1-a" "$1-b") ;;
  m6) version=m6; suites=(q3 q35 q35think) ;;
  q3|q35|q35think) version=m6; suites=("$1") ;;
  m5) version=m5; suites=(examples grounding) ;;
  examples|grounding) version=m5; suites=("$1") ;;
  both) suites=(choice loop) ;;
  *) suites=("$1") ;;
esac
# Check every plan before spawning any billable worker. Each CLI invocation detaches one function.
run_id="$(date -u +%y%m%d-%H%M%S)-$$"
for suite in "${suites[@]}"; do
  python3.12 -B exp_align/data/harness_study.py --suite "$suite"
done
submit_study() {
  local suite="$1" minutes=7 cap=0.75
  case "$suite" in
    q3|q35) minutes=4; cap=0.40 ;;
    q35think|confirm-*) cap=0.70 ;;
    tail35|access35) minutes=6; cap=0.60 ;;
    access3) minutes=3; cap=0.30 ;;
  esac
  shift
  python3.12 -B exp_align/infra/launch_sgo.py "harness-$suite" \
    --job-id "t5c-$version-$suite-$run_id" --timeout-min "$minutes" --usd-per-hour 6 \
    --max-spend-usd "$cap" --remaining-usd "$cap" "$@"
}
for suite in "${suites[@]}"; do submit_study "$suite" >/dev/null; done
for suite in "${suites[@]}"; do
  echo "Study $suite   /studies/t5c-$version-$suite-$run_id"
done
if [[ ${2:-} != --execute ]]; then
  echo "Dry run only. No jobs submitted."
elif [[ $version != m4 && ${#suites[@]} -gt 1 ]]; then
  pids=()
  for suite in "${suites[@]}"; do
    submit_study "$suite" --execute &
    pids+=("$!")
  done
  rc=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "Check ${suites[$i]} on Modal before retrying. Another study may still be running." >&2
      rc=1
    fi
  done
  exit "$rc"
else
  for suite in "${suites[@]}"; do submit_study "$suite" --execute; done
fi
