#!/bin/bash

############ [1] Batching Run ############
# 获取脚本所在目录的绝对路径
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# 获取项目根目录 (假设脚本位于scripts/目录下)
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"

############
LABEL="Bus-2"
THREADS="${THREADS:-24}"
TASK="algopuzzlevqa"
DATA_FILE="${DATA_FILE:-$PROJECT_DIR/$TASK/data/data.json}"
LOG_DIR="$PROJECT_DIR/$TASK/logs/$LABEL"
OUT_DIR="$PROJECT_DIR/$TASK/results/$LABEL"
CACHE_DIR="$PROJECT_DIR/$TASK/cache"
MAX_TIME=600

# 多智能体系统代码路径
MULTI_AGENT_PATH="$PROJECT_DIR/solve_new.py"
############

# 打印关键路径信息，用于调试
echo "PROJECT_DIR: $PROJECT_DIR"
echo "DATA_FILE: $DATA_FILE"
echo "MULTI_AGENT_PATH: $MULTI_AGENT_PATH"

# 检查多智能体文件是否存在
if [ ! -f "$MULTI_AGENT_PATH" ]; then
    echo "错误: 找不到多智能体代码文件: $MULTI_AGENT_PATH"
    echo "请确认文件路径，然后修改此脚本中的MULTI_AGENT_PATH变量"
    
fi

cd "$PROJECT_DIR" || exit 1
export PYTHONPATH="$PROJECT_DIR/..:$PYTHONPATH"
mkdir -p "$LOG_DIR"
mkdir -p "$OUT_DIR"
mkdir -p "$CACHE_DIR"

# Define the array of specific indices
indices=($(seq 100 300))

# Skip indices if the output file already exists
new_indices=()
for i in "${indices[@]}"; do
    if [ ! -f "$OUT_DIR/output_$i.json" ]; then
        new_indices+=($i)
    else
        echo "Output file already exists: $OUT_DIR/output_$i.json"
    fi
done
indices=("${new_indices[@]}")
echo "Final indices: ${indices[@]}"

# Check if indices array is empty
if [ ${#indices[@]} -eq 0 ]; then
    echo "All tasks completed."
else
    # Function to run the task for a single index
    run_task() {
        local i=$1
        echo "Running task for index $i"
        python "$MULTI_AGENT_PATH" \
        --original-tools \
        --index $i \
        --task "$TASK" \
        --data_file "$DATA_FILE" \
        --output_json_dir "$OUT_DIR" \
        --log_dir "$LOG_DIR/$i" \
        --output_types "direct" \
        --max_time "$MAX_TIME" \
        --max_steps 20 \
        --verbose \
        2>&1 | tee "$LOG_DIR/$i.log"
        
        # 检查命令是否成功执行
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then
            echo "错误：处理索引 $i 时出现问题"
            return 1
        else
            echo "Completed task for index $i"
        fi
        echo "------------------------"
    }

    # 不使用parallel，改用顺序执行便于调试
    # for i in "${indices[@]}"; do
    #     run_task $i
    # done
    
    # 当确认一切正常后，可以取消下面的注释，使用并行执行
    export -f run_task
    export MULTI_AGENT_PATH TASK DATA_FILE LOG_DIR OUT_DIR CACHE_DIR MAX_TIME
    parallel -j "$THREADS" run_task ::: "${indices[@]}" || exit 1
    
    echo "All tasks completed."
fi

############ [2] Calculate Scores ############
cd "$PROJECT_DIR" || exit 1

RESPONSE_TYPE="direct_output"
CALCULATE_SCRIPT="$PROJECT_DIR/$TASK/calculate_score.py"

# 检查计算脚本是否存在
if [ ! -f "$CALCULATE_SCRIPT" ]; then
    echo "警告: 找不到评分脚本: $CALCULATE_SCRIPT"
    echo "跳过评分步骤"
else
    # 检查结果目录中是否有文件
    result_count=$(ls -1 "$OUT_DIR"/output_*.json 2>/dev/null | wc -l)
    if [ "$result_count" -eq 0 ]; then
        echo "警告: 结果目录 "$OUT_DIR" 中没有输出文件，跳过评分"
    else
        echo "找到 $result_count 个结果文件，执行评分..."
        python "$CALCULATE_SCRIPT" \
        --data_file "$DATA_FILE" \
        --result_dir "$OUT_DIR" \
        --response_type $RESPONSE_TYPE \
        --output_file "$OUT_DIR/final_results_$RESPONSE_TYPE.json" \
        | tee "$OUT_DIR/final_score_$RESPONSE_TYPE.log"
    fi
fi
