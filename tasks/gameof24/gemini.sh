#!/usr/bin/env bash
set -eu
task_dir="$(cd "$(dirname "$0")" && pwd)"
# Original run label, workers, first/last item, and per-item timeout (seconds).
exec bash "$task_dir/../run_busma.sh" "$task_dir" "gemini-2.5-new-Plan" 32 100 299 300
