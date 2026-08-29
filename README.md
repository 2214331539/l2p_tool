# Tool-L2P Toolret Multi-Seed Baseline

This branch keeps only the Toolret Transaction query-disjoint L2P protocol
named `Tool-L2P-Fair-QueryDisjoint-OneEpoch`.

## Code Layout

- `tool_l2p/data.py`: ToolHCL retrieval JSON parsing, stage/task loading, and train/validation splitting.
- `tool_l2p/model.py`: frozen LLaMA backbone, prompt keys, prompt embeddings, top-k prompt selection, prompted LLaMA forward, and global classifier.
- `tool_l2p/metrics.py`: Recall@1/3/5, NDCG@1/3/5, MRR, prompt-usage diagnostics, and continual-learning summaries.
- `tool_l2p/experiment.py`: create-run, data audit, smoke test, training, evaluation, and finalization CLI.
- `tool_l2p/configs/tool_l2p_transaction_fair_query_disjoint_oneepoch.json`: seed 42 configuration.
- `tool_l2p/configs/tool_l2p_transaction_fair_query_disjoint_oneepoch_seed43_single_gpu.json`: seed 43 configuration.
- `tool_l2p/configs/tool_l2p_transaction_fair_query_disjoint_oneepoch_seed44_single_gpu.json`: seed 44 configuration.
- `tool_l2p/scripts/run_transaction_fair_query_disjoint_oneepoch.sh`: one-run launcher.
- `tool_l2p/scripts/run_transaction_fair_query_disjoint_multiseed.sh`: sequential seed 42/43/44 launcher.

## Retained Experiment

The retained protocol is:

```text
Tool-L2P-Fair-QueryDisjoint-OneEpoch
training_ce_scope=current_stage
incremental_replay_strategy=none
checkpoint_selection_scope=seen_validation_weighted
filter_eval_train_query_overlap=false
epochs=1 for base/task1/task2/task3/task4
seeds=42,43,44
```

Outputs and checkpoints are managed under `/data/ptf/l2p`:

```text
/data/ptf/l2p/fair_runs
/data/ptf/l2p/fair_artifacts
```

## Run

From this repository root:

```bash
tool_l2p/scripts/run_transaction_fair_query_disjoint_multiseed.sh
```

Run one seed by selecting its config and GPU list:

```bash
TOOL_L2P_CONFIG=tool_l2p/configs/tool_l2p_transaction_fair_query_disjoint_oneepoch_seed43_single_gpu.json \
TOOL_L2P_GPUS=0 tool_l2p/scripts/run_transaction_fair_query_disjoint_oneepoch.sh
```

## Data Requirements

The run reads globally query-disjoint Toolret Transaction data from:

```text
/data/ptf/coda/fair_data/transaction_global_query_disjoint
```

The frozen LLaMA backbone is expected at `/data/ptf/models_hf/Meta-Llama-3-8B`.
