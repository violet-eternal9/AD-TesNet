#!/usr/bin/env python3
"""Create reproducible NWPU-RESISC45 manifests using its 20% protocol."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path,
        default=Path(__file__).resolve().parents[1] / "manifests" / "nwpu-resisc45",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-ratio", type=float, choices=(0.1, 0.2), default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.1,
                        help="Fraction of the official training pool reserved for validation.")
    return parser.parse_args()


def main():
    args = parse_args()
    root = args.data_root.resolve()
    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    if len(class_dirs) != 45:
        raise ValueError(f"Expected 45 classes, found {len(class_dirs)} in {root}")
    class_to_idx = {path.name: index for index, path in enumerate(class_dirs)}
    rng = random.Random(args.seed)
    rows, invalid = [], []
    dimensions = Counter()
    split_counts = Counter()
    per_class = {}
    for class_dir in class_dirs:
        images = sorted(path for path in class_dir.iterdir() if path.is_file())
        if len(images) != 700:
            raise ValueError(f"Expected 700 images in {class_dir}, found {len(images)}")
        for path in images:
            try:
                with Image.open(path) as image:
                    dimensions[f"{image.width}x{image.height}"] += 1
                    image.verify()
            except Exception as exc:
                invalid.append({"path": str(path), "error": str(exc)})
        if invalid:
            raise ValueError(f"Invalid images found; see first record: {invalid[0]}")
        rng.shuffle(images)
        development_size = round(len(images) * args.training_ratio)
        validation_size = max(1, round(development_size * args.validation_fraction))
        train_size = development_size - validation_size
        counts = Counter()
        for index, path in enumerate(images):
            split = "train" if index < train_size else "val"
            if index >= development_size:
                split = "test"
            rows.append({
                "path": path.relative_to(root).as_posix(),
                "label": class_to_idx[class_dir.name],
                "class_name": class_dir.name,
                "split": split,
            })
            counts[split] += 1
            split_counts[split] += 1
        per_class[class_dir.name] = dict(counts)

    ratio_name = f"{int(args.training_ratio * 100)}pct-seed{args.seed}"
    output = (args.output_root / ratio_name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda row: (row["split"], row["label"], row["path"]))
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "class_to_idx.json").write_text(
        json.dumps(class_to_idx, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "dataset": "NWPU-RESISC45",
        "source": "https://arxiv.org/abs/1703.00121",
        "dataset_root": str(root),
        "split_seed": args.seed,
        "official_training_ratio": args.training_ratio,
        "validation_fraction_within_training_pool": args.validation_fraction,
        "num_classes": len(class_dirs),
        "num_images": len(rows),
        "split_counts": dict(split_counts),
        "image_dimensions": dict(dimensions),
        "per_class_split_counts": per_class,
        "invalid_images": invalid,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"NWPU-RESISC45: {len(rows)} images, {len(class_dirs)} classes, "
          f"splits={dict(split_counts)} -> {output}")


if __name__ == "__main__":
    main()
