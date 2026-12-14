#!/usr/bin/env bash
# Use the Modal CLI's Python environment even when the user's active environment differs.
set -euo pipefail
cd "$(dirname "$0")/../.."
modal_path="$(command -v modal)" || { echo "Modal CLI required" >&2; exit 1; }
python_path="$(dirname "$(realpath "$modal_path")")/python"
exec "$python_path" -B -m exp_align.infra.paper_study "$@"
