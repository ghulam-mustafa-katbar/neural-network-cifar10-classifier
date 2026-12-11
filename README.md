# Neural Network CIFAR-10 Classifier

A reproducible PyTorch project for **Module 4: Image Classification on CIFAR-10**. It turns the Colab exercise into a small, installable repository, with a command-line experiment runner, validation-based model selection, a held-out test evaluation, and an explicitly illustrative example summary.

**Author:** Ghulam Mustafa

> **Important:** The numbers in [`reports/example_experiment_summary.csv`](reports/example_experiment_summary.csv) are synthetic demonstration data, not results from training. Run the experiments on your own hardware to produce genuine metrics.

## What this project does

CIFAR-10 contains 60,000 color images of size `32 × 32` across ten object categories. The 50,000 official training images are split into 40,000 training and 10,000 validation examples using a fixed seed; the official 10,000-image test set is held out until model selection is complete.

This project uses **fully connected neural networks (MLPs)** implemented in PyTorch. The baseline flattens each image into 3,072 pixel values and predicts one of ten classes. Follow-up runs compare learning rates, optimizers, hidden-layer size, dropout, weight decay, and early stopping. These experiments are useful for learning, but an MLP discards the image's 2D spatial structure; a convolutional neural network (CNN) is a natural next step for stronger image classification.

## Repository layout

```text
.
├── notebooks/
│   └── README.md
├── reports/
│   ├── EXAMPLE_RESULTS.md
│   └── example_experiment_summary.csv
├── src/
│   └── cifar10_classifier/
│       ├── __init__.py
│       ├── data.py
│       ├── experiments.py
│       ├── models.py
│       └── train.py
├── tests/
│   └── test_models.py
├── .gitignore
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.10 or newer
- PyTorch and Torchvision
- Optional: a CUDA-capable GPU for faster training

Install the package and dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

For a GPU-enabled PyTorch install, use the install command recommended by the [official PyTorch selector](https://pytorch.org/get-started/locally/) for your operating system and CUDA version.

## Run the project

Run all eight controlled experiments:

```bash
python -m cifar10_classifier.train --output-dir artifacts
```

The CIFAR-10 dataset is downloaded automatically the first time, into `data/`. The command prints per-epoch training and validation metrics, selects a checkpoint using **validation accuracy** (breaking ties with validation loss), and evaluates the selected checkpoint against the test set once. It writes the actual run metrics to `artifacts/experiment_summary.csv` and the selected checkpoint to `artifacts/best_model.pt`. Both generated paths are ignored by Git.

Quick smoke run with one epoch per experiment:

```bash
python -m cifar10_classifier.train --epochs 1 --output-dir artifacts
```

Use `--help` to see all options. On CPU, all eight experiments can take a while; for a quicker first check, use the smoke-run command or run on a GPU.

To run the unit tests:

```bash
python -m pip install -e ".[dev]"
pytest
```

## Experiment plan

All runs use seed `42` and the same train/validation split. Runs 2–6 make the listed comparison in sequence. Run 7 follows the dropout run and adds both AdamW and weight decay `0.01`; Run 8 adds early stopping to Run 7. This makes the regularization sequence practical to compare while clearly recording the coupled optimizer/weight-decay change.

| Run | Configuration | Epochs | Controlled change |
|---|---|---:|---|
| 1 | MLP, SGD, learning rate `0.1` | 10 | Baseline |
| 2 | MLP, SGD, learning rate `0.01` | 10 | Learning rate |
| 3 | MLP, Adam, learning rate `0.001` | 10 | Optimizer |
| 4 | Two-hidden-layer MLP (`512`, `512`), Adam | 10 | Architecture |
| 5 | Two-hidden-layer MLP (`512`, `512`), Adam | 20 | Training duration |
| 6 | Two-hidden-layer MLP, dropout `0.3`, Adam | 20 | Dropout |
| 7 | Two-hidden-layer MLP, dropout `0.3`, AdamW, weight decay `0.01` | 20 | Adam → AdamW and adds weight decay |
| 8 | Run 7 configuration with early stopping (patience 3) | Up to 20 | Early stopping |

The runner records each run's best validation loss and its corresponding validation accuracy. It does not use test-set results to choose a model.

## Understanding the summary

`reports/example_experiment_summary.csv` demonstrates the output format using **made-up values** so the report is populated before a training run. Its `data_status` column explicitly marks every row `synthetic_example`; do not cite these numbers as measured performance. [`reports/EXAMPLE_RESULTS.md`](reports/EXAMPLE_RESULTS.md) gives an illustrative summary and per-class breakdown. The run command writes a separate `artifacts/experiment_summary.csv` with genuine measurements and marks them `measured`.

The MLP results are a learning baseline, not a state-of-the-art benchmark. Real accuracy depends on the environment, library versions, and training configuration. Compare runs using validation metrics, then use the selected model's test metrics only as a final estimate of generalization.

## Use in Google Colab

1. Upload or clone this repository in Colab.
2. Select a GPU runtime if available.
3. Install dependencies with `!pip install -e .`.
4. Run `!python -m cifar10_classifier.train --output-dir artifacts`.

The original notebook exercise can be followed alongside the package code; see [`notebooks/README.md`](notebooks/README.md).

## Dataset and attribution

CIFAR-10 was created by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton. See the [CIFAR-10 dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) for dataset details and usage information. This repository downloads the dataset through Torchvision and does not redistribute it.

## License

This project is released under the MIT License; see [`LICENSE`](LICENSE).
