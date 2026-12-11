"""Train, compare, and evaluate the CIFAR-10 MLP experiments."""

import argparse
import csv
import random
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from cifar10_classifier.data import CLASS_NAMES, create_loaders
from cifar10_classifier.experiments import Experiment, default_experiments

SEED = 42


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    return total_loss / count, correct / count


def make_optimizer(experiment: Experiment, model: nn.Module) -> torch.optim.Optimizer:
    if experiment.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=experiment.learning_rate)
    if experiment.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=experiment.learning_rate)
    if experiment.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=experiment.learning_rate,
            weight_decay=experiment.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {experiment.optimizer}")


def run_experiment(
    experiment: Experiment,
    loaders: tuple[
        torch.utils.data.DataLoader,
        torch.utils.data.DataLoader,
        torch.utils.data.DataLoader,
    ],
    seed: int,
    device: torch.device,
) -> tuple[dict, nn.Module]:
    seed_everything(seed)
    train_loader, val_loader, _ = loaders
    if train_loader.generator is not None:
        train_loader.generator.manual_seed(seed)
    model = experiment.create_model().to(device)
    optimizer = make_optimizer(experiment, model)
    loss_fn = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_accuracy = 0.0
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    bad_epochs = 0

    for epoch in range(1, experiment.epochs + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()

        train_loss, _ = evaluate(model, train_loader, loss_fn, device)
        val_loss, val_accuracy = evaluate(model, val_loader, loss_fn, device)
        print(
            f"Run {experiment.run} | epoch {epoch:2d}/{experiment.epochs} "
            f"| train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
            f"| val_accuracy {val_accuracy:.4f}"
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if (
                experiment.early_stopping_patience is not None
                and bad_epochs >= experiment.early_stopping_patience
            ):
                print(f"Early stopping run {experiment.run} at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    result = {
        "data_status": "measured",
        "run": experiment.run,
        "model": "MLP-128" if experiment.run <= 3 else "MLP-512x2",
        "optimizer": experiment.optimizer.upper(),
        "learning_rate": experiment.learning_rate,
        "epochs": best_epoch,
        "dropout": experiment.dropout,
        "weight_decay": experiment.weight_decay,
        "best_val_loss": best_loss,
        "best_val_accuracy": best_accuracy,
        "test_accuracy": "",
        "notes": experiment.name,
    }
    return result, model


def evaluate_test_set(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[float, float, dict[str, float]]:
    model.eval()
    correct_by_class = torch.zeros(len(CLASS_NAMES), dtype=torch.long)
    total_by_class = torch.zeros(len(CLASS_NAMES), dtype=torch.long)
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            predictions = logits.argmax(dim=1)
            total_loss += loss_fn(logits, labels).item() * labels.size(0)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            for class_index in range(len(CLASS_NAMES)):
                class_mask = labels == class_index
                total_by_class[class_index] += class_mask.sum().cpu()
                correct_by_class[class_index] += (
                    ((predictions == labels) & class_mask).sum().cpu()
                )
    class_accuracy = {
        name: (correct_by_class[i].item() / total_by_class[i].item())
        for i, name in enumerate(CLASS_NAMES)
    }
    return total_loss / total, correct / total, class_accuracy


def write_summary(results: list[dict], output_file: Path) -> None:
    fieldnames = list(results[0])
    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="CIFAR-10 download directory")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for outputs")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--epochs",
        type=int,
        help="Override the epoch count for every run (useful for a smoke test)",
    )
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be at least 1")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    experiments = default_experiments(epochs=args.epochs)
    loaders = create_loaders(data_dir=args.data_dir, seed=args.seed)
    results = []
    best_model = None
    best_result = None

    for experiment in experiments:
        result, model = run_experiment(experiment, loaders, args.seed, device)
        results.append(result)
        if best_result is None or (
            result["best_val_accuracy"], -result["best_val_loss"]
        ) > (best_result["best_val_accuracy"], -best_result["best_val_loss"]):
            best_result, best_model = result, model

    assert best_result is not None and best_model is not None
    _, _, test_loader = loaders
    test_loss, test_accuracy, test_class_accuracy = evaluate_test_set(
        best_model, test_loader, device
    )
    best_result["test_accuracy"] = test_accuracy
    print(
        f"\nSelected run {best_result['run']} by validation metrics. "
        f"Test loss: {test_loss:.4f} | test accuracy: {test_accuracy:.4f}"
    )
    print("Per-class test accuracy:")
    for class_name, accuracy in test_class_accuracy.items():
        print(f"  {class_name:12s} {accuracy:.3f}")
    hardest = min(test_class_accuracy, key=test_class_accuracy.get)
    print(f"Hardest class: {hardest} ({test_class_accuracy[hardest]:.3f})")

    write_summary(results, output_dir / "experiment_summary.csv")
    torch.save(
        {
            "model_state_dict": best_model.state_dict(),
            "run": best_result["run"],
            "class_names": CLASS_NAMES,
            "seed": args.seed,
        },
        output_dir / "best_model.pt",
    )
    print(f"Saved summary and checkpoint in {output_dir}.")


if __name__ == "__main__":
    main()
