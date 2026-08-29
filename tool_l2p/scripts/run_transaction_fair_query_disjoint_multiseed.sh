#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER="$REPO_ROOT/tool_l2p/scripts/run_transaction_fair_query_disjoint_oneepoch.sh"

run_seed() {
  local config="$1"
  local gpus="$2"
  local port="$3"

  TOOL_L2P_CONFIG="$REPO_ROOT/tool_l2p/configs/$config" \
  TOOL_L2P_GPUS="$gpus" \
  TOOL_L2P_PORT="$port" \
    "$RUNNER"
}

run_seed \
  tool_l2p_transaction_fair_query_disjoint_oneepoch.json \
  "${TOOL_L2P_SEED42_GPUS:-0,1,2}" \
  "${TOOL_L2P_SEED42_PORT:-29641}"
run_seed \
  tool_l2p_transaction_fair_query_disjoint_oneepoch_seed43_single_gpu.json \
  "${TOOL_L2P_SEED43_GPUS:-0}" \
  "${TOOL_L2P_SEED43_PORT:-29643}"
run_seed \
  tool_l2p_transaction_fair_query_disjoint_oneepoch_seed44_single_gpu.json \
  "${TOOL_L2P_SEED44_GPUS:-0}" \
  "${TOOL_L2P_SEED44_PORT:-29645}"
