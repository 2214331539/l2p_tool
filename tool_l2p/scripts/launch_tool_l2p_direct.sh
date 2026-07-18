#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/PTF/ScienceSpace/ToolHCL/Tool-l2p/l2p"
PYTHON="/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/.venv/bin/python"
ENTRY_SCRIPT="$REPO_ROOT/tool_l2p/run_experiment.py"

COMMAND="${1:?Usage: launch_tool_l2p_direct.sh COMMAND RUN_DIR CONFIG GPUS NUM_PROCESSES}"
RUN_DIR="${2:?Usage: launch_tool_l2p_direct.sh COMMAND RUN_DIR CONFIG GPUS NUM_PROCESSES}"
CONFIG="${3:?Usage: launch_tool_l2p_direct.sh COMMAND RUN_DIR CONFIG GPUS NUM_PROCESSES}"
GPUS="${4:?Usage: launch_tool_l2p_direct.sh COMMAND RUN_DIR CONFIG GPUS NUM_PROCESSES}"
NUM_PROCESSES="${5:?Usage: launch_tool_l2p_direct.sh COMMAND RUN_DIR CONFIG GPUS NUM_PROCESSES}"

cd "$REPO_ROOT"
export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false

exec "$PYTHON" -m accelerate.commands.launch \
  --main_process_port 0 \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision bf16 \
  "$ENTRY_SCRIPT" "$COMMAND" --config "$CONFIG" --run-dir "$RUN_DIR"
