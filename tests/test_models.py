import pytest
import torch

from cifar10_classifier.models import BigMLP, MLP


@pytest.mark.parametrize("model", [MLP(), BigMLP(), BigMLP(dropout=0.3)])
def test_model_outputs_ten_class_logits(model):
    output = model(torch.zeros(2, 3, 32, 32))
    assert output.shape == (2, 10)


def test_big_mlp_rejects_invalid_dropout():
    with pytest.raises(ValueError, match="dropout"):
        BigMLP(dropout=1.0)
