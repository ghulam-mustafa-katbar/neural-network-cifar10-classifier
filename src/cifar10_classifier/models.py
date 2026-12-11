"""Fully connected neural-network architectures for CIFAR-10."""

from torch import Tensor, nn


class MLP(nn.Module):
    """Baseline network with one 128-unit hidden layer."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.network(inputs)


class BigMLP(nn.Module):
    """Two-hidden-layer MLP with optional dropout regularization."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 10),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.network(inputs)
