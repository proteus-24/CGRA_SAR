from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.npy'}


@dataclass
class DatasetBundle:
    train: Optional[DataLoader]
    val: Optional[DataLoader]
    test: Optional[DataLoader]
    class_names: List[str]
    class_to_idx: Dict[str, int]
    train_size: int
    val_size: int
    test_size: int


def _discover_classes(root: Path) -> List[str]:
    if not root.exists():
        raise FileNotFoundError(f'Dataset directory does not exist: {root}')
    classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
    if not classes:
        raise ValueError(
            f'No class subdirectories were found under {root}. '
            'Expected an ImageFolder-like layout: split/class_name/*.png'
        )
    return classes


def _scan_samples(root: Path, class_to_idx: Dict[str, int]) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    for class_name, class_idx in class_to_idx.items():
        class_dir = root / class_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.rglob('*')):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((path, class_idx))
    if not samples:
        raise ValueError(f'No supported image files were found under {root}.')
    return samples


def _stratified_split(
    samples: Sequence[Tuple[Path, int]],
    val_split: float,
    seed: int,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    if not 0.0 < val_split < 1.0:
        raise ValueError('val_split must be in the interval (0, 1).')

    rng = random.Random(seed)
    per_class: Dict[int, List[Tuple[Path, int]]] = {}
    for sample in samples:
        per_class.setdefault(sample[1], []).append(sample)

    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []
    for class_idx, class_samples in per_class.items():
        class_samples = list(class_samples)
        rng.shuffle(class_samples)
        n_val = max(1, int(round(len(class_samples) * val_split)))
        if n_val >= len(class_samples):
            n_val = max(1, len(class_samples) - 1)
        val_samples.extend(class_samples[:n_val])
        train_samples.extend(class_samples[n_val:])
    return train_samples, val_samples


def _load_grayscale_image(path: Path) -> Image.Image:
    suffix = path.suffix.lower()
    if suffix == '.npy':
        array = np.load(path)
        array = np.asarray(array)
        if array.ndim == 3:
            array = array[..., 0]
        if array.ndim != 2:
            raise ValueError(f'Expected a 2D array in {path}, got shape {array.shape}.')
        array = array.astype(np.float32)
        if array.max() > 1.0 or array.min() < 0.0:
            min_val = float(array.min())
            max_val = float(array.max())
            denom = max(max_val - min_val, 1e-6)
            array = (array - min_val) / denom
        array = np.clip(array * 255.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(array, mode='L')

    image = Image.open(path)
    return image.convert('L')


class SarFolderDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        class_names: Sequence[str],
        image_size: int = 128,
        mean: float = 0.5,
        std: float = 0.5,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.class_names = list(class_names)
        self.image_size = image_size
        self.mean = mean
        self.std = std
        self.augment = augment
        self.random = random.Random(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, image: Image.Image) -> Image.Image:
        if self.random.random() < 0.5:
            image = ImageOps.mirror(image)
        if self.random.random() < 0.5:
            image = ImageOps.flip(image)
        return image

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, target = self.samples[index]
        tensor = load_sar_image_as_tensor(
            path=path,
            image_size=self.image_size,
            mean=self.mean,
            std=self.std,
            augment=self.augment,
            rng=self.random,
        )
        return tensor, target


def load_sar_image_as_tensor(
    path: Path | str,
    image_size: int = 128,
    mean: float = 0.5,
    std: float = 0.5,
    augment: bool = False,
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    path = Path(path)
    image = _load_grayscale_image(path)
    image = image.resize((image_size, image_size), Image.BILINEAR)

    if augment:
        rng = rng or random.Random()
        if rng.random() < 0.5:
            image = ImageOps.mirror(image)
        if rng.random() < 0.5:
            image = ImageOps.flip(image)

    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f'Expected a grayscale image, got array shape {array.shape} for {path}.')

    if array.max() > 1.0:
        array = array / 255.0

    tensor = torch.from_numpy(array).unsqueeze(0)
    tensor = (tensor - mean) / max(std, 1e-8)
    return tensor


def create_dataloaders(
    train_dir: Optional[str] = None,
    val_dir: Optional[str] = None,
    test_dir: Optional[str] = None,
    image_size: int = 128,
    batch_size: int = 64,
    num_workers: int = 4,
    mean: float = 0.5,
    std: float = 0.5,
    val_split: float = 0.1,
    seed: int = 42,
) -> DatasetBundle:
    if train_dir is None and val_dir is None and test_dir is None:
        raise ValueError('At least one of train_dir, val_dir, or test_dir must be provided.')

    class_names: List[str]
    if train_dir is not None:
        class_names = _discover_classes(Path(train_dir))
    elif val_dir is not None:
        class_names = _discover_classes(Path(val_dir))
    else:
        class_names = _discover_classes(Path(test_dir))
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    def make_loader(
        samples: Optional[Sequence[Tuple[Path, int]]],
        augment: bool,
        shuffle: bool,
    ) -> Optional[DataLoader]:
        if not samples:
            return None
        dataset = SarFolderDataset(
            samples=samples,
            class_names=class_names,
            image_size=image_size,
            mean=mean,
            std=std,
            augment=augment,
            seed=seed,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )

    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []
    test_samples: List[Tuple[Path, int]] = []

    if train_dir is not None:
        train_samples = _scan_samples(Path(train_dir), class_to_idx)
        if val_dir is None:
            train_samples, val_samples = _stratified_split(train_samples, val_split=val_split, seed=seed)
    if val_dir is not None:
        val_samples = _scan_samples(Path(val_dir), class_to_idx)
    if test_dir is not None:
        test_samples = _scan_samples(Path(test_dir), class_to_idx)

    train_loader = make_loader(train_samples, augment=True, shuffle=True)
    val_loader = make_loader(val_samples, augment=False, shuffle=False)
    test_loader = make_loader(test_samples, augment=False, shuffle=False)

    return DatasetBundle(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        class_names=class_names,
        class_to_idx=class_to_idx,
        train_size=len(train_samples),
        val_size=len(val_samples),
        test_size=len(test_samples),
    )
