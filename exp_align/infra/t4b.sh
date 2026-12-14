#!/usr/bin/env bash
# Resolve the same Python and SDK as the user's installed Modal CLI.
set -euo pipefail
cd "$(dirname "$0")/../.."
modal_path="$(command -v modal)" || { echo "Modal CLI required" >&2; exit 1; }
python_path="$(dirname "$(realpath "$modal_path")")/python"
exec "$python_path" -B -m exp_align.infra.t4b "$@"
