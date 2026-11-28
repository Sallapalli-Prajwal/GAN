import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


MNIST_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_mnist(train: bool, data_root: str) -> datasets.MNIST:
    return datasets.MNIST(
        root=data_root,
        train=train,
        download=True,
        transform=MNIST_TRANSFORM,
    )


def make_loader(
    dataset: datasets.MNIST,
    batch_size: int,
    seed: int,
    shuffle: bool,
) -> DataLoader:
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


def class_counts(dataset: datasets.MNIST) -> torch.Tensor:
    targets = dataset.targets
    if not isinstance(targets, torch.Tensor):
        targets = torch.tensor(targets)
    return torch.bincount(targets.long(), minlength=10).cpu()
