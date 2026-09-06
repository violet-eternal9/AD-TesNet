#!/usr/bin/env python3
"""Create a deterministic manifest for the 35-class RSI-CB256 dataset."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("256",), default="256")
    parser.add_argument(
        "--data-root", type=Path, required=True,
        help="Parent directory containing RSI-CB256.",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=Path(__file__).resolve().parents[1] / "manifests",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser.parse_args()


def split_sizes(size, train_ratio, val_ratio):
    val_size = max(1, round(size * val_ratio))
    test_size = max(1, round(size * (1 - train_ratio - val_ratio)))
    return size - val_size - test_size, val_size


def prepare_variant(variant, args):
    dataset_name = f"RSI-CB{variant}"
    root = (args.data_root / dataset_name).resolve()
    output = (args.output_root / dataset_name.lower()).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    class_dirs = sorted(
        path for path in root.glob("*/*") if path.is_dir()
    )
    class_to_idx = {
        class_dir.name: index for index, class_dir in enumerate(class_dirs)
    }
    if len(class_to_idx) != len(class_dirs):
        raise ValueError("Leaf class names must be unique across superclasses")

    rng = random.Random(args.seed)
    rows = []
    invalid = []
    dimensions = Counter()
    unexpected_dimensions = []
    class_counts = defaultdict(Counter)
    for class_dir in class_dirs:
        images = sorted(path for path in class_dir.iterdir() if path.is_file())
        valid = []
        for path in images:
            try:
                with Image.open(path) as image:
                    dimensions[f"{image.width}x{image.height}"] += 1
                    expected = (int(variant), int(variant))
                    if image.size != expected:
                        unexpected_dimensions.append({
                            "path": path.relative_to(root).as_posix(),
                            "width": image.width,
                            "height": image.height,
                        })
                    image.verify()
                valid.append(path)
            except Exception as exc:
                invalid.append({"path": str(path), "error": str(exc)})
        rng.shuffle(valid)
        train_size, val_size = split_sizes(
            len(valid), args.train_ratio, args.val_ratio
        )
        for index, path in enumerate(valid):
            split = "train" if index < train_size else "val"
            if index >= train_size + val_size:
                split = "test"
            relative = path.relative_to(root)
            row = {
                "path": relative.as_posix(),
                "label": class_to_idx[class_dir.name],
                "class_name": class_dir.name,
                "super_class": relative.parts[0],
                "split": split,
            }
            rows.append(row)
            class_counts[class_dir.name][split] += 1

    rows.sort(key=lambda row: (row["split"], row["label"], row["path"]))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "class_to_idx.json").write_text(
        json.dumps(class_to_idx, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "dataset": dataset_name,
        "dataset_root": str(root),
        "seed": args.seed,
        "ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": 1 - args.train_ratio - args.val_ratio,
        },
        "num_classes": len(class_dirs),
        "num_images": len(rows),
        "num_invalid_images": len(invalid),
        "image_dimensions": dict(dimensions.most_common()),
        "unexpected_dimensions": unexpected_dimensions,
        "class_counts": {
            name: dict(class_counts[name]) for name in class_to_idx
        },
        "invalid_images": invalid,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"{dataset_name}: {len(rows)} images, {len(class_dirs)} classes -> {output}"
    )


def main():
    args = parse_args()
    if not 0 < args.train_ratio < 1 or not 0 < args.val_ratio < 1:
        raise ValueError("Ratios must be between zero and one")
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train-ratio + val-ratio must be less than one")
    prepare_variant(args.variant, args)


if __name__ == "__main__":
    main()
