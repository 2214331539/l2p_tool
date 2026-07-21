# Tool-L2P Faithful CLFixed Oneepoch

This package contains the retained ToolHCL L2P comparison implementation.
Historical light, early, DSI publish, StageCE, and stabilized variants have
been removed from this workspace.

## Training Mechanism

- Backbone: frozen LLaMA loaded from `/data/ptf/models_hf/Meta-Llama-3-8B`.
- Trainable parameters: prompt embeddings, prompt keys, fusion/prompt path inside the L2P wrapper, and the global tool classifier.
- Prompt selection: unprompted query representation is compared with learnable prompt keys; top-k prompts are selected with cosine similarity.
- Classification: selected prompts are inserted into the frozen LLaMA path, the classification representation is passed to one global classifier over all visible tool IDs.
- Incremental learning: task1/task2/task3 train with balanced previous-stage replay plus current-stage data.
- CE scope: `global_visible`, so the loss is computed over all tools visible at the checkpoint stage.
- Checkpoint selection: `seen_validation_weighted`, so the best checkpoint is selected using validation performance over all seen tasks.
- Evaluation: task-wise cells evaluate each official eval split against all checkpoint-visible tools.

## Files

- `data.py`: ToolHCL retrieval data parsing and validation splitting.
- `model.py`: frozen LLaMA Tool-L2P model.
- `metrics.py`: retrieval and continual-learning metrics.
- `experiment.py`: CLI implementation.
- `run_experiment.py`: file-path entrypoint for Accelerate.
- `configs/tool_l2p_faithful_cl_fixed_oneepoch.json`: retained config.
- `scripts/run_tool_l2p_faithful.sh`: full launch script.
- `scripts/audit_tool_l2p_faithful.py`: completed-run audit helper.

## Run

```bash
cd /home/PTF/ScienceSpace/ToolHCL/Tool-l2p/l2p
python -m tool_l2p.experiment create-run \
  --config tool_l2p/configs/tool_l2p_faithful_cl_fixed_oneepoch.json
tool_l2p/scripts/run_tool_l2p_faithful.sh <run_dir>
```

Outputs are written under `/data/ptf/l2p`.
