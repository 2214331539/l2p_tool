#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${TOOL_L2P_CONFIG:-$REPO_ROOT/tool_l2p/configs/tool_l2p_faithful_cl_fixed_oneepoch.json}"
ENTRY_MODULE="tool_l2p.experiment"
ENTRY_SCRIPT="$REPO_ROOT/tool_l2p/run_experiment.py"
PYTHON="${PYTHON_BIN:-/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/.venv/bin/python}"
ACCELERATE=("$PYTHON" -m accelerate.commands.launch)
GPUS="${TOOL_L2P_FAITHFUL_GPUS:-1,3}"
RUN_DIR="${1:-}"

cd "$REPO_ROOT"
export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false

if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="$("$PYTHON" -m "$ENTRY_MODULE" create-run --config "$CONFIG" | tail -n 1)"
fi
if [[ ! -d "$RUN_DIR" ]]; then
  echo "Run directory does not exist: $RUN_DIR" >&2
  exit 2
fi

exec > >(tee -a "$RUN_DIR/console.log") 2>&1
echo "Tool-L2P-Faithful run: $RUN_DIR"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
mkdir -p /data/ptf/l2p
echo "$RUN_DIR" > /data/ptf/l2p/latest_run.txt

if [[ ! -s "$RUN_DIR/data_audit.json" ]]; then
  "$PYTHON" -m "$ENTRY_MODULE" data-audit --config "$CONFIG" --run-dir "$RUN_DIR"
fi
if [[ "${TOOL_L2P_SKIP_SMOKE:-0}" != "1" ]] && { [[ ! -s "$RUN_DIR/smoke_test.json" ]] || ! "$PYTHON" -c \
  'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' \
  "$RUN_DIR/smoke_test.json"; }; then
  "$PYTHON" -m "$ENTRY_MODULE" smoke --config "$CONFIG" --run-dir "$RUN_DIR"
elif [[ "${TOOL_L2P_SKIP_SMOKE:-0}" == "1" ]]; then
  echo "Skipping smoke because TOOL_L2P_SKIP_SMOKE=1"
fi

"${ACCELERATE[@]}" --num_processes 2 --mixed_precision bf16 \
  "$ENTRY_SCRIPT" train-all --config "$CONFIG" --run-dir "$RUN_DIR"

if [[ ! -s "$RUN_DIR/metrics.json" ]]; then
  "${ACCELERATE[@]}" --num_processes 2 --mixed_precision bf16 \
    "$ENTRY_SCRIPT" evaluate-all --config "$CONFIG" --run-dir "$RUN_DIR"
fi

"$PYTHON" -m "$ENTRY_MODULE" finalize --config "$CONFIG" --run-dir "$RUN_DIR"
"$PYTHON" "$REPO_ROOT/tool_l2p/scripts/audit_tool_l2p_faithful.py" --run-dir "$RUN_DIR"
echo "Tool-L2P-Faithful complete: $RUN_DIR"
