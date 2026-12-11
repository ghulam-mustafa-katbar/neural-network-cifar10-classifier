"""CIFAR-10 dataset and reproducible data-loader helpers."""

from torch import Generator
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def create_loaders(
    data_dir: str = "data",
    seed: int = 42,
    batch_size: int = 64,
    eval_batch_size: int = 256,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Download CIFAR-10 and return deterministic train, validation, and test loaders."""
    transform = transforms.ToTensor()
    full_train = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_data = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )
    train_data, val_data = random_split(
        full_train,
        (40_000, 10_000),
        generator=Generator().manual_seed(seed),
    )
    shuffle_generator = Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=eval_batch_size,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=eval_batch_size,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader
