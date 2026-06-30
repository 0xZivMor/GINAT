# GINAT: Large Language Models Enhance Graph Learning Without Graph Serialization

This repository contains code, experiments and visualization utilities for exploring how large language model (LLM) embeddings can be used as node or graph-level features in graph neural networks (GNNs). The project focuses on comparing backbones (e.g., vanilla embeddings vs. LLM-derived embeddings such as `qwen3`) across architectures (GCN, GIN, GAT, GATv2, GraphSAGE, GPS, etc.) and datasets (OGB, TUDatasets, custom splits).

## Table of Contents

1. [Features](#features)
2. [Installation](#installation)
3. [Running experiments (Hydra / `main.py`)](#running-experiments-hydra--mainpy)
4. [Usage Examples](#usage-examples)
5. [Datasets and formats](#datasets-and-formats)
6. [Code structure and model architecture](#code-structure-and-model-architecture)
7. [License](#license)


## Features

- Training and evaluation harness (trainer.py) for standard GNNs.
- Utilities to embed text descriptions and use them as node features (`embed_text.py`).
- Multiple model implementations (see `models.py`).

## Installation

The project targets Python 3.10+ (development used 3.10). Install dependencies with:

   python -m pip install -r requirements.txt

If you use conda:

   conda create -n llm4gfm python=3.10 -y
   conda activate llm4gfm
   pip install -r requirements.txt

Notes:
- GPU support requires PyTorch with CUDA. If you plan to train large models, install a CUDA-enabled PyTorch build following https://pytorch.org/get-started/locally/.
- For working with OGB datasets, the repo expects environment-specific dataset locations; see `config/data.yaml` for dataset roots.

## Running experiments (Hydra / `main.py`)

This project uses Hydra-style configuration overrides via the `main.py` entrypoint. Options are namespaced and can be overridden on the command line using `key=value` syntax (dot notation supported for nested keys). Use `task=<dataset>` to choose a dataset from `config/data.yaml` and `seed=<int>` to set a random seed.

Note: the commands shown below are examples derived from internal run templates. Adapt placeholders (LLM model names, prompt file paths, wandb experiment names) for your environment before running.

Example (GAT + Qwen embeddings on ZINC, 4 layers) — concise single-line Hydra invocation derived from the script:

```bash
python main.py task=zinc seed=630 train.epochs=100 model.num_layers=4 model.hidden_channels=256 model.backbone=gat extra_features.llm="QWEN_MODEL" extra_features.prompts_path="mol_descriptions.json" wandb.name="gat-qwen4-zinc-4l-1"
```

If you want to run the same experiment across multiple seeds (the internal scripts do this), a compact, public-friendly bash loop is:

```bash
for seed in 630 1312 15052010; do
   python main.py task=zinc seed=${seed} train.epochs=100 train.batch_size=1024 model.num_layers=4 model.hidden_channels=256 model.backbone=gat extra_features.llm="QWEN_MODEL" extra_features.prompts_path="mol_descriptions.json" wandb.name="gat-qwen4-zinc-4l-${seed}"
done
```

Example (GIN/GINE vanilla baseline on ZINC, 3 layers) — concise single-line invocation derived from the script:

```bash
python main.py task=zinc seed=630 model.num_layers=3 model.hidden_channels=256 model.backbone=gine eval_vanilla=true wandb.name="gin-vanilla-zinc-3l-1"
```

Multi-seed loop for the GIN baseline:

```bash
for seed in 630 1312 15052010; do
   python main.py task=zinc seed=${seed} model.num_layers=3 model.hidden_channels=256 model.backbone=gine eval_vanilla=true wandb.name="gin-vanilla-zinc-3l-${seed}"
done
```


## Usage Examples

Run a single training run using `main.py` and Hydra-style overrides. The examples earlier in this document are verbatim invocations you can run as-is or adapt.

Run a minimal training job (Hydra-style `main.py` example):

   python main.py task=imdbb model.architecture=gatv2 model.backbone=vanilla model.num_layers=3 model.hidden_channels=256 train.epochs=5

Notes on arguments:
- `task` : dataset name (e.g., `redditm5`, `imdbb`, `molhiv`, `zinc`, `nci1`)
- `model.architecture` : one of the implemented GNNs (`gcn`, `gin`, `gat`, `gatv2`, `graphsage`, `graphconv`, `gps`) - check `config/` for available names
- `model.backbone` : embedding backbone (e.g., `vanilla`, `qwen4`, `thickrandom`)
- `model.num_layers`, `model.hidden_channels` : model depth and hidden width (commonly 1-6 layers; widths like 64, 128, 256)
## Datasets and formats

The repository works with a mixture of dataset sources. Common ones used here include:

- OGB (Open Graph Benchmark): `ogbg-molhiv`, `ogbn-arxiv`, `ogbn-products`.
- TUDatasets / small molecule datasets (e.g., `mutag`, `enzymes`, `nci1`).



If you add new datasets, follow the same column names to make them compatible with the provided notebooks and plotting utilities.

## Code structure and model architecture

High-level layout:

 - `trainer.py` : training and evaluation loop. Entry point for model training.
 - `models.py` : model implementations and helper functions.
 - `embed_text.py` : utilities to convert text descriptions into vector embeddings to be used as node features.

Model contract (typical):

- Inputs: graph (edge_index, node features), batch indices (if batched)
- Outputs: per-graph scores (classification/regression), optionally per-node outputs
- Error modes: missing features, mismatched shapes (expected clear error messages), missing dataset files

Typical architectures implemented:

- GCN: standard graph convolutional network layers.
- GIN / GraphConv: powerful message-passing variants for graph-level tasks.
- GraphSAGE: neighborhood aggregation with optional pooling.
- GAT / GATv2: attention-based message passing.
- GPS: generalized pre-transformer-style graph model.

Hyperparameters commonly tuned:

- Hidden width (e.g., 64, 128, 256)
- Number of layers (1-6)
- Learning rate, weight decay, dropout
- Backbone embedding type (vanilla, qwen4, random)

## License

This project does not include an explicit license file by default. If you want a permissive license, consider adding an `LICENSE` file with the MIT license. Until then, assume the repository is private/undisclosed and ask the maintainer for licensing terms.
