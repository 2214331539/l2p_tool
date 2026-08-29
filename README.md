# Tool-L2P ToolBench Baseline V1

This branch keeps only the ToolBench baseline V1 protocol named
`Tool-L2P-Faithful-CLFixed` with the one-epoch reproduction configuration.

## Code Layout

- `tool_l2p/data.py`: ToolHCL retrieval JSON parsing, stage/task loading, and train/validation splitting.
- `tool_l2p/model.py`: frozen LLaMA backbone, prompt keys, prompt embeddings, top-k prompt selection, prompted LLaMA forward, and global classifier.
- `tool_l2p/metrics.py`: Recall@1/3/5, NDCG@1/3/5, MRR, prompt-usage diagnostics, and continual-learning summaries.
- `tool_l2p/experiment.py`: create-run, data audit, smoke test, training, evaluation, and finalization CLI.
- `tool_l2p/configs/tool_l2p_faithful_cl_fixed_oneepoch.json`: the retained CLFixed oneepoch config.
- `tool_l2p/scripts/run_tool_l2p_faithful.sh`: full launch script for data audit, smoke, train-all, evaluate-all, finalize, and audit.

## Retained ToolBench Experiment

The retained version is the completed ToolBench CLFixed oneepoch run:

```text
Tool-L2P-Faithful-CLFixed
training_ce_scope=global_visible
incremental_replay_strategy=balanced_previous_stage_train
checkpoint_selection_scope=seen_validation_weighted
filter_eval_train_query_overlap=true
epochs=1 for base/task1/task2/task3
```

Outputs and checkpoints are managed under `/data/ptf/l2p`:

```text
/data/ptf/l2p/runs/tool_l2p_faithful_cl_fixed_oneepoch_seed42_20260718_031851
/data/ptf/l2p/artifacts/tool_l2p_faithful_cl_fixed_oneepoch_seed42_20260718_031851
```

## Run

From this repository root:

```bash
python -m tool_l2p.experiment create-run \
  --config tool_l2p/configs/tool_l2p_faithful_cl_fixed_oneepoch.json
```

Then run the full pipeline:

```bash
tool_l2p/scripts/run_tool_l2p_faithful.sh <run_dir>
```

The script defaults to
`/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/.venv/bin/python` and
`CUDA_VISIBLE_DEVICES=1,3`. Override them with:

```bash
PYTHON_BIN=/path/to/python TOOL_L2P_FAITHFUL_GPUS=0,1 \
  tool_l2p/scripts/run_tool_l2p_faithful.sh <run_dir>
```

## Data Requirements

The run reads ToolHCL retrieval data from:

```text
/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/data/base/raw/retrieval_train.json
/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/data/base/raw/retrieval_eval.json
/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/data/task1/raw/retrieval_train.json
/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/data/task1/raw/retrieval_eval.json
/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/data/task2/raw/retrieval_train.json
/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/data/task2/raw/retrieval_eval.json
/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/data/task3/raw/retrieval_train.json
/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/data/task3/raw/retrieval_eval.json
```

The frozen LLaMA backbone is expected at `/data/ptf/models_hf/Meta-Llama-3-8B`.
