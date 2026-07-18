#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/PTF/ScienceSpace/ToolHCL/Tool-l2p/l2p"
PYTHON="/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/.venv/bin/python"

TRAIN_PID="${1:?Usage: wait_then_eval_tool_l2p.sh TRAIN_PID RUN_DIR CONFIG GPUS NUM_PROCESSES}"
RUN_DIR="${2:?Usage: wait_then_eval_tool_l2p.sh TRAIN_PID RUN_DIR CONFIG GPUS NUM_PROCESSES}"
CONFIG="${3:?Usage: wait_then_eval_tool_l2p.sh TRAIN_PID RUN_DIR CONFIG GPUS NUM_PROCESSES}"
GPUS="${4:?Usage: wait_then_eval_tool_l2p.sh TRAIN_PID RUN_DIR CONFIG GPUS NUM_PROCESSES}"
NUM_PROCESSES="${5:?Usage: wait_then_eval_tool_l2p.sh TRAIN_PID RUN_DIR CONFIG GPUS NUM_PROCESSES}"

cd "$REPO_ROOT"
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  sleep 300
done

if [[ ! -s "$RUN_DIR/checkpoints/task3/best.pt" ]]; then
  echo "Training process $TRAIN_PID ended without task3 best checkpoint; evaluation skipped."
  exit 1
fi

"$REPO_ROOT/tool_l2p/scripts/launch_tool_l2p_direct.sh" \
  evaluate-all "$RUN_DIR" "$CONFIG" "$GPUS" "$NUM_PROCESSES"

"$PYTHON" "$REPO_ROOT/tool_l2p/run_experiment.py" \
  finalize --config "$CONFIG" --run-dir "$RUN_DIR"
