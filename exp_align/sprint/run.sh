#!/usr/bin/env bash
# The launchers own their approval and budget checks. Never infer a launch from the stage.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
stage="${1:-help}"
if (( $# )); then shift; fi
case "$stage" in
  t4b|t4bm) module=exp_align.infra.t4b ;;
  t5) module=exp_align.infra.paper_study ;;
  t6) module=exp_align.infra.t6_mixed ;;
  score) module=exp_align.data.collect; set -- score "$@" ;;
  review) module=exp_align.data.qwen_review; set -- review "$@" ;;
  explain) module=exp_align.sprint.explain ;;
  judge) module=exp_align.eval.paper_judge ;;
  t6b|release) module=exp_align.sprint.release ;;
  t7) module=exp_align.sprint.wave; set -- "$@" --arms a1 ;;
  t8) module=exp_align.sprint.wave; set -- "$@" --arms a2 a3 ;;
  wave) module=exp_align.sprint.wave ;;
  t8b) module=exp_align.sprint.dots ;;
  t9) module=exp_align.sprint.evaluate ;;
  audit) module=exp_align.infra.audit_submission ;;
  help) echo "Stages: t4b t5 t6 score review t6b explain release wave t8b t9 judge audit. Supply STAGE --help for options."; exit 0 ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
python_path="${SPRINT_PYTHON:-python3.12}"
if [[ -z "${SPRINT_PYTHON:-}" && "$stage" =~ ^(t4b|t4bm|t5|t6|wave|t7|t8)$ ]] && command -v modal >/dev/null; then
  python_path="$(dirname "$(realpath "$(command -v modal)")")/python"
fi
exec "$python_path" -B -m "$module" "$@"
