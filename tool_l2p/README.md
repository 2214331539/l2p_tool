# Tool-L2P Toolret Multi-Seed Baseline

This package contains only the retained Toolret Transaction query-disjoint
L2P comparison protocol and its seed 42/43/44 configurations.

## Training Mechanism

- Backbone: frozen LLaMA loaded from `/data/ptf/models_hf/Meta-Llama-3-8B`.
- Trainable parameters: prompt embeddings, prompt keys, fusion/prompt path inside the L2P wrapper, and the global tool classifier.
- Prompt selection: unprompted query representation is compared with learnable prompt keys; top-k prompts are selected with cosine similarity.
- Classification: selected prompts are inserted into the frozen LLaMA path, the classification representation is passed to one global classifier over all visible tool IDs.
- Incremental learning: base followed by task1/task2/task3/task4 without replay.
- CE scope: `current_stage`; evaluation still ranks against every visible tool.
- Checkpoint selection: `seen_validation_weighted`, so the best checkpoint is selected using validation performance over all seen tasks.
- Evaluation: task-wise cells evaluate each official eval split against all checkpoint-visible tools.

## Files

- `data.py`: ToolHCL retrieval data parsing and validation splitting.
- `model.py`: frozen LLaMA Tool-L2P model.
- `metrics.py`: retrieval and continual-learning metrics.
- `experiment.py`: CLI implementation.
- `run_experiment.py`: file-path entrypoint for Accelerate.
- `configs/tool_l2p_transaction_fair_query_disjoint_oneepoch.json`: seed 42 config.
- `configs/tool_l2p_transaction_fair_query_disjoint_oneepoch_seed43_single_gpu.json`: seed 43 config.
- `configs/tool_l2p_transaction_fair_query_disjoint_oneepoch_seed44_single_gpu.json`: seed 44 config.
- `scripts/run_transaction_fair_query_disjoint_oneepoch.sh`: single-run launcher.
- `scripts/run_transaction_fair_query_disjoint_multiseed.sh`: three-seed launcher.

## Run

```bash
tool_l2p/scripts/run_transaction_fair_query_disjoint_multiseed.sh
```

Outputs are written under `/data/ptf/l2p/fair_runs` and checkpoints under
`/data/ptf/l2p/fair_artifacts`.
