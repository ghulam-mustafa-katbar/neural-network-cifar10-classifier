"""Experiment configurations for controlled CIFAR-10 comparisons."""

from dataclasses import dataclass

from torch import nn

from cifar10_classifier.models import BigMLP, MLP


@dataclass(frozen=True)
class Experiment:
    run: int
    name: str
    model_factory: type[nn.Module]
    optimizer: str
    learning_rate: float
    epochs: int
    dropout: float = 0.0
    weight_decay: float = 0.0
    early_stopping_patience: int | None = None

    def create_model(self) -> nn.Module:
        if self.model_factory is MLP:
            return MLP()
        return BigMLP(dropout=self.dropout)


def default_experiments(epochs: int | None = None) -> list[Experiment]:
    """Return the eight experiments from the course project."""

    def duration(original: int) -> int:
        return original if epochs is None else epochs

    return [
        Experiment(1, "Baseline MLP-128, SGD lr=0.1", MLP, "sgd", 0.1, duration(10)),
        Experiment(2, "MLP-128, SGD lr=0.01", MLP, "sgd", 0.01, duration(10)),
        Experiment(3, "MLP-128, Adam lr=0.001", MLP, "adam", 0.001, duration(10)),
        Experiment(4, "MLP-512x2, Adam, 10 epochs", BigMLP, "adam", 0.001, duration(10)),
        Experiment(5, "MLP-512x2, Adam, 20 epochs", BigMLP, "adam", 0.001, duration(20)),
        Experiment(6, "MLP-512x2, dropout=0.3", BigMLP, "adam", 0.001, duration(20), 0.3),
        Experiment(
            7, "MLP-512x2, dropout=0.3, AdamW wd=0.01", BigMLP,
            "adamw", 0.001, duration(20), 0.3, 0.01,
        ),
        Experiment(
            8, "Run 7 with early stopping (patience=3)", BigMLP,
            "adamw", 0.001, duration(20), 0.3, 0.01, 3,
        ),
    ]
