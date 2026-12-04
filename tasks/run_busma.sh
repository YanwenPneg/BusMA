#!/usr/bin/env bash
# Invoked by the task-specific launchers with their original batch settings.
set -euo pipefail
task_dir=$1
task=$(basename "$task_dir")
project_dir=$(dirname "$task_dir")
label=${RUN_LABEL:-$2}
threads=${THREADS:-$3}
first=${FIRST_INDEX:-$4}
last=${LAST_INDEX:-$5}
max_time=$6
data_file=${DATA_FILE:-$task_dir/data/data.json}
run_dir=$task_dir
if [[ -n ${BUSMA_RUN_ROOT:-} ]]; then run_dir="$BUSMA_RUN_ROOT/$task"; fi
out_dir="$run_dir/results/$label"
log_dir="$run_dir/logs/$label"

if ! [[ $threads =~ ^[1-9][0-9]*$ && $first =~ ^(0|[1-9][0-9]*)$ && $last =~ ^(0|[1-9][0-9]*)$ ]] || (( first > last )); then
    echo "Set a positive THREADS and a valid inclusive FIRST_INDEX..LAST_INDEX." >&2
    exit 2
fi
export PYTHONPATH="$project_dir/..${PYTHONPATH:+:$PYTHONPATH}"
if [[ $task == gpqa && -z ${DATA_FILE:-} && ! -e $data_file ]]; then
    python -m tasks.prepare_data gpqa --data-dir "$task_dir/data"
fi
python -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    size = len(json.load(f))
if int(sys.argv[2]) >= size:
    sys.exit(f"Requested index {sys.argv[2]} but the data file has {size} rows. Check FIRST_INDEX and LAST_INDEX.")' "$data_file" "$last"

mkdir -p "$out_dir" "$log_dir"
run_item() {
    set -o pipefail
    local index=$1
    local -a cmd=(python "$project_dir/solve_new.py")
    if [[ $task == mmlu-pro ]] && command -v timeout >/dev/null; then
        cmd=(timeout "$((max_time + 60))" "${cmd[@]}")
    fi
    "${cmd[@]}" --original-tools --index "$index" --task "$task" \
        --data_file "$data_file" --output_json_dir "$out_dir" --log_dir "$log_dir/$index" \
        --output_types direct --max_time "$max_time" --max_steps 20 --verbose \
        2>&1 | tee "$log_dir/$index.log" || return 1
    [[ -s "$out_dir/output_$index.json" ]]
}
pending=()
for ((i=first; i<=last; i++)); do
    if [[ ! -s "$out_dir/output_$i.json" ]]; then pending+=("$i"); fi
done
if (( threads == 1 )); then
    for i in "${pending[@]}"; do run_item "$i"; done
elif (( ${#pending[@]} )); then
    export -f run_item
    export task project_dir max_time data_file out_dir log_dir
    SHELL="$BASH" parallel --halt soon,fail=1 -j "$threads" run_item ::: "${pending[@]}"
fi

python "$task_dir/calculate_score.py" --data_file "$data_file" --result_dir "$out_dir" \
    --log_dir "$log_dir" --response_type direct_output --output_file final_results_direct_output.json \
    | tee "$out_dir/final_score_direct_output.log"
