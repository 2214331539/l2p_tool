#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${TOOL_L2P_CONFIG:-$REPO_ROOT/tool_l2p/configs/tool_l2p_transaction_fair_query_disjoint_oneepoch.json}"
PYTHON="${PYTHON_BIN:-/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/.venv/bin/python}"
ENTRY_SCRIPT="$REPO_ROOT/tool_l2p/run_experiment.py"
GPUS="${TOOL_L2P_GPUS:-5,6,7}"
PORT="${TOOL_L2P_PORT:-29641}"
RUN_DIR="${1:-}"
IFS=',' read -r -a GPU_IDS <<< "$GPUS"
WORLD_SIZE="${TOOL_L2P_WORLD_SIZE:-${#GPU_IDS[@]}}"

cd "$REPO_ROOT"
export CUDA_VISIBLE_DEVICES="$GPUS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="$("$PYTHON" -m tool_l2p.experiment create-run --config "$CONFIG" | tail -n 1)"
fi
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/fair_protocol_console.log") 2>&1
echo "Fair L2P run: $RUN_DIR"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "WORLD_SIZE=$WORLD_SIZE"

"$PYTHON" "$ENTRY_SCRIPT" data-audit --config "$CONFIG" --run-dir "$RUN_DIR"
"$PYTHON" -m accelerate.commands.launch \
  --num_processes "$WORLD_SIZE" --mixed_precision bf16 --main_process_port "$PORT" \
  "$ENTRY_SCRIPT" train-all --config "$CONFIG" --run-dir "$RUN_DIR"
"$PYTHON" -m accelerate.commands.launch \
  --num_processes "$WORLD_SIZE" --mixed_precision bf16 --main_process_port "$((PORT + 1))" \
  "$ENTRY_SCRIPT" evaluate-all --config "$CONFIG" --run-dir "$RUN_DIR"

echo "Fair L2P training and global evaluation complete: $RUN_DIR"
