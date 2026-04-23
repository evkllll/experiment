from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    num_classes: int


class CUB200Dataset(Dataset):
    """CUB-200-2011 dataset parser using official txt annotations."""

    def __init__(self, root: str | Path, train: bool, transform: Callable | None = None) -> None:
        self.root = self._resolve_root(Path(root))
        self.images_root = self.root / "images"
        self.transform = transform
        self.samples = self._load_samples(train=train)

    @staticmethod
    def _resolve_root(root: Path) -> Path:
        candidates = [root / "CUB_200_2011", root]
        for candidate in candidates:
            if (candidate / "images.txt").exists() and (candidate / "train_test_split.txt").exists():
                return candidate
        raise FileNotFoundError(
            "Cannot find CUB-200-2011 annotation files. Expected them under "
            f"'{root / 'CUB_200_2011'}' or '{root}'."
        )

    def _read_id_map(self, filename: str) -> dict[int, str]:
        output: dict[int, str] = {}
        with (self.root / filename).open("r", encoding="utf-8") as file:
            for line in file:
                idx, value = line.strip().split(" ", maxsplit=1)
                output[int(idx)] = value
        return output

    def _read_split_map(self) -> dict[int, bool]:
        output: dict[int, bool] = {}
        with (self.root / "train_test_split.txt").open("r", encoding="utf-8") as file:
            for line in file:
                idx, is_train = line.strip().split(" ", maxsplit=1)
                output[int(idx)] = bool(int(is_train))
        return output

    def _load_samples(self, train: bool) -> list[tuple[Path, int]]:
        image_map = self._read_id_map("images.txt")
        class_map = {k: int(v) for k, v in self._read_id_map("image_class_labels.txt").items()}
        split_map = self._read_split_map()

        samples: list[tuple[Path, int]] = []
        for image_id, rel_path in image_map.items():
            is_train = split_map[image_id]
            if is_train != train:
                continue
            image_path = self.images_root / rel_path
            label = class_map[image_id] - 1  # Convert from [1, 200] to [0, 199].
            samples.append((image_path, label))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[object, int]:
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _build_transforms(image_size: int) -> tuple[Callable, Callable]:
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return train_transform, eval_transform


def build_dataloaders(
    dataset_name: str,
    data_root: str | Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    download: bool = False,
) -> DatasetBundle:
    train_transform, eval_transform = _build_transforms(image_size=image_size)
    root = Path(data_root)
    dataset_key = dataset_name.lower()

    if dataset_key == "cub":
        train_set = CUB200Dataset(root=root, train=True, transform=train_transform)
        val_set = CUB200Dataset(root=root, train=False, transform=eval_transform)
        num_classes = 200
    elif dataset_key == "cars":
        train_set = datasets.StanfordCars(
            root=str(root),
            split="train",
            download=download,
            transform=train_transform,
        )
        val_set = datasets.StanfordCars(
            root=str(root),
            split="test",
            download=download,
            transform=eval_transform,
        )
        num_classes = 196
    elif dataset_key == "aircraft":
        train_set = datasets.FGVCAircraft(
            root=str(root),
            split="train",
            class_type="variant",
            download=download,
            transform=train_transform,
        )
        val_set = datasets.FGVCAircraft(
            root=str(root),
            split="val",
            class_type="variant",
            download=download,
            transform=eval_transform,
        )
        num_classes = 100
    else:
        raise ValueError("dataset_name must be one of: cub, cars, aircraft")

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return DatasetBundle(train_loader=train_loader, val_loader=val_loader, num_classes=num_classes)
