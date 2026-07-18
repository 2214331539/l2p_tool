# Tool-L2P Faithful / CLFixed

This directory is the self-contained ToolHCL L2P implementation.

## Files

- `data.py`: ToolHCL retrieval data parsing, global tool-id mapping checks, query-group validation split.
- `model.py`: frozen LLaMA backbone, prompt keys, prompt embeddings, Top-k prompt selection, prompted LLaMA forward, global classifier.
- `metrics.py`: Recall@1/3/5, NDCG@1/3/5, MRR, prompt-usage diagnostics, continual-learning summaries.
- `experiment.py`: CLI commands for run creation, data audit, smoke test, training, evaluation, final report.
- `configs/tool_l2p_faithful_cl_fixed.json`: current CL-fixed experiment config.
- `configs/tool_l2p_faithful_fixed_run_config.json`: exact archived config from the completed fixed run.
- `configs/tool_l2p_faithful.json`: migrated earlier faithful config.
- `scripts/run_tool_l2p_faithful.sh`: single-script launch path using `python -m tool_l2p.experiment`.

## CLFixed Changes

The completed `Tool-L2P-Faithful` run showed high current-task retrieval but severe forgetting.
`Tool-L2P-Faithful-CLFixed` keeps the same frozen LLaMA + prompt-pool model, but fixes the training protocol:

- `incremental_replay_strategy=balanced_previous_stage_train`: incremental stages mix balanced old-task train queries as positive replay.
- `checkpoint_selection_scope=seen_validation_weighted`: best checkpoints are selected by all seen tasks' validation performance, not current-task validation only.
- `filter_eval_train_query_overlap=true`: official eval queries that also appear in the same stage's train split are removed during evaluation.
- `training_ce_scope=global_visible`: CE is computed over all checkpoint-visible tools.
- Evaluation cells now explicitly record that query/labels come from the eval task's official split while candidates are all checkpoint-visible tools.

These changes make this an enhanced CL-fixed L2P comparison, not the pure no-replay faithful baseline.

## Commands

From `/home/PTF/ScienceSpace/ToolHCL/Tool-l2p/l2p`:

```bash
python -m tool_l2p.experiment create-run \
  --config tool_l2p/configs/tool_l2p_faithful_cl_fixed.json
```

Then run the full pipeline:

```bash
tool_l2p/scripts/run_tool_l2p_faithful.sh <run_dir>
```

Or run commands manually:

```bash
python -m tool_l2p.experiment data-audit --config tool_l2p/configs/tool_l2p_faithful_cl_fixed.json --run-dir <run_dir>
python -m tool_l2p.experiment smoke --config tool_l2p/configs/tool_l2p_faithful_cl_fixed.json --run-dir <run_dir>
python -m accelerate.commands.launch --num_processes 2 --mixed_precision bf16 \
  -m tool_l2p.experiment train-all --config tool_l2p/configs/tool_l2p_faithful_cl_fixed.json --run-dir <run_dir>
python -m accelerate.commands.launch --num_processes 2 --mixed_precision bf16 \
  -m tool_l2p.experiment evaluate-all --config tool_l2p/configs/tool_l2p_faithful_cl_fixed.json --run-dir <run_dir>
python -m tool_l2p.experiment finalize --config tool_l2p/configs/tool_l2p_faithful_cl_fixed.json --run-dir <run_dir>
```
