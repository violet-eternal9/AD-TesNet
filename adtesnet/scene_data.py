"""Shared manifest dataset utilities for remote-sensing scene classification."""

import csv
import math
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TF

from util.preprocess import mean, std


class RandomQuarterTurn:
    def __call__(self, image):
        return TF.rotate(image, random.choice((0, 90, 180, 270)))


class ManifestImageDataset(Dataset):
    def __init__(self, root, manifest, split, transform=None, decode_max_size=1024):
        self.root = Path(root)
        self.transform = transform
        self.decode_max_size = decode_max_size
        with Path(manifest).open(newline="", encoding="utf-8") as stream:
            self.samples = [row for row in csv.DictReader(stream) if row["split"] == split]
        if not self.samples:
            raise ValueError(f"No samples for split {split!r} in {manifest}")
        self.targets = [int(row["label"]) for row in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        with Image.open(self.root / row["path"]) as image:
            image.draft("RGB", (self.decode_max_size, self.decode_max_size))
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"])


def build_transforms(image_size):
    normalize = transforms.Normalize(mean=mean, std=std)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.70, 1.0)),
        RandomQuarterTurn(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])
    push_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    return train_transform, eval_transform, push_transform


def make_weighted_sampler(targets, power=0.5, seed=42):
    counts = Counter(targets)
    weights = torch.tensor(
        [math.pow(counts[target], -power) for target in targets], dtype=torch.double
    )
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
