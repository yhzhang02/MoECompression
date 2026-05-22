# moe_research

`moe_research` is a research workspace for MoE/SMoE model compression, expert pruning, expert merging, and multimodal MoE evaluation. It keeps several independent subprojects, experiment scripts, local dataset caches, and quick validation utilities in one place, making it useful for reproducing experiments, comparing compression strategies, and testing the memory or inference behavior of MoE models such as Qwen, GLM, and Mixtral.

## Directory Structure

- `reap/`: The REAP (Router-weighted Expert Activation Pruning) project, with scripts for MoE expert pruning, expert merging, calibration, evaluation, and SFT.
- `vlm_expert_merging/`: VLM/LLM expert merging and pruning experiments, including HC-SMoE, REAP, DEIM, and spectral energy diagnostics.
- `mode-pd/`: MoNE/Mode-PD experiments, including OLMoE pruning, distillation, pretraining, and evaluation scripts.
- `lm-evaluation-harness/` and `lm-evaluation-harness-old/`: Language model evaluation harnesses used for LM Eval results.
- `lmms-eval/`: Multimodal model evaluation toolkit.
- `dataset/`: Local dataset cache, including C4, COCO, GQA, TextVQA, VG, and related data.
- `ours/`: Local exploration scripts, such as Qwen3-VL MoE memory and inference tests.
- `val/`: GPU occupation and stability validation utilities, including CUDA/C++ build artifacts.

## Environment Setup

The subprojects use different dependency versions, so separate environments are recommended.

REAP:

```bash
cd moe_research/reap
bash scripts/build.sh
cp .env.template .env
```

`reap/scripts/build.sh` uses `uv` to create a Python 3.12 environment and installs dependencies from `pyproject.toml`, including `torch==2.7.1`, `transformers==4.55.0`, `vllm==0.10.0`, `lm-eval`, and `evalplus`.

VLM/LLM expert merging:

```bash
cd moe_research/vlm_expert_merging
pip install -r requirements.txt
```

Mode-PD:

```bash
cd moe_research/mode-pd
pip install -r requirements.txt
```

If local wheels are needed, choose the matching `flash_attn-*.whl` for the current CUDA, PyTorch, and Python versions.

## Common Entry Points

REAP expert pruning:

```bash
cd moe_research/reap
bash experiments/pruning-cli.sh 0 Qwen/Qwen3-30B-A3B reap 42 0.25 theblackcat102/evol-codealpaca-v1 true true true false false
```

REAP expert merging:

```bash
cd moe_research/reap
bash experiments/merging-cli.sh 0 Qwen/Qwen3-30B-A3B hc_smoe 42 0.25 theblackcat102/evol-codealpaca-v1 true true true false false
```

REAP layer-wise calibration pruning:

```bash
cd moe_research/reap
bash experiments/pruning-layerwise-cli.sh
```

VLM/LLM DEIM and REAP diagnostics:

```bash
cd moe_research/vlm_expert_merging
bash experiment.sh
```

Mode-PD training or evaluation examples:

```bash
cd moe_research/mode-pd
bash scripts/pretrain_mone.sh
bash scripts/evaluate_olmoe_3b.sh
```

Qwen3-VL MoE local inference test:

```bash
cd moe_research
python ours/qwen3_vram_test.py
```

## Data and Model Paths

Many scripts use local absolute paths such as `/mnt/data4/zyh/models/...`, `/mnt/videodata/...`, or `../../models/...`. When moving the workspace to another machine or directory, check these files first:

- `ours/qwen3_vram_test.py`
- `vlm_expert_merging/experiment.sh`
- `mode-pd/scripts/*.sh`
- `reap/experiments/*.sh`
- `reap/.env`

The `dataset/` directory contains large local data files. It is intended for local use and should generally not be pushed to a remote repository.

## Notes

- Most experiments require large model weights and multiple GPUs. Check `CUDA_VISIBLE_DEVICES`, model paths, dataset paths, and batch sizes before running.
- `reap/`, `vlm_expert_merging/`, and `mode-pd/` are mostly independent subprojects. Use separate environments if dependency versions conflict.
- `val/val.py` calls `libgg.so` through `ctypes` to occupy GPU memory, which is useful for memory and utilization stability tests.
- `lm-evaluation-harness*` and `lmms-eval` are evaluation tool directories. Avoid running all tests from the workspace root.

## Suggested Workflow

1. Decide the experiment type: REAP pruning, expert merging, VLM expert compression, or Mode-PD/OLMoE.
2. Enter the relevant subproject directory and install that subproject's dependencies.
3. Update model paths, dataset paths, GPU selection, and output paths in the scripts.
4. Run a small smoke test with fewer samples, a smaller `n_sentences`, or a smaller `eval_limit`.
5. Scale up calibration data, evaluation tasks, and output directories for the final run.
