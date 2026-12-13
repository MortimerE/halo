#!/usr/bin/env bash
# From halo-private. Each study has its own detached app, supervisor and output directory.
set -euo pipefail
if [[ ! -f exp_align/data/harness_study.py || ! -f exp_align/infra/launch_sgo.py ]]; then
  echo "Run from halo-private." >&2
  exit 2
fi
if [[ $# -gt 2 || ! ${1:-both} =~ ^(both|choice|loop)$ || ( $# -eq 2 && $2 != --execute ) ]]; then
  echo "Usage: bash exp_align/infra/phase_b.sh [both|choice|loop] [--execute]" >&2
  exit 2
fi
suites=(choice loop)
if [[ ${1:-both} != both ]]; then suites=("$1"); fi
# Check both plans before spawning any billable worker. Each CLI invocation detaches a single function.
run_id="$(date -u +%y%m%d-%H%M%S)-$$"
for suite in "${suites[@]}"; do
  python3.12 -B exp_align/data/harness_study.py --suite "$suite"
done
submit_study() {
  local suite="$1"
  shift
  python3.12 -B exp_align/infra/launch_sgo.py "harness-$suite" \
    --job-id "t5c-m4-$suite-$run_id" --timeout-min 7 --usd-per-hour 6 \
    --max-spend-usd 0.75 --remaining-usd 0.75 "$@"
}
for suite in "${suites[@]}"; do submit_study "$suite" >/dev/null; done
for suite in "${suites[@]}"; do
  echo "Study $suite   /studies/t5c-m4-$suite-$run_id"
  if [[ ${2:-} == --execute ]]; then submit_study "$suite" --execute; fi
done
if [[ ${2:-} != --execute ]]; then echo "Dry run only. No jobs submitted."; fi
