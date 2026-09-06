#!/usr/bin/env python3
"""Create paper-ready intrinsic evidence panels for AD-TesNet."""

import argparse
import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.ad_tesnet import construct_ad_tesnet
from adtesnet import settings_rsicb as settings
from adtesnet.dataset_profiles import get_profile
from adtesnet.scene_data import ManifestImageDataset, build_transforms


HARD_PAIRS = {
    "church": "palace",
    "palace": "church",
    "railway": "railway_station",
    "railway_station": "railway",
    "medium_residential": "dense_residential",
    "dense_residential": "medium_residential",
}


def load_model(run_dir, profile, device):
    config = json.loads((run_dir / "config.json").read_text())
    shape = (
        profile.num_classes * settings.concepts_per_class,
        settings.prototype_channels,
        1,
        1,
    )
    model = construct_ad_tesnet(
        pretrained=False,
        img_size=settings.img_size,
        prototype_shape=shape,
        num_classes=profile.num_classes,
        gate_gamma=config.get("gate_gamma", 0.5),
        deformable_points=config.get("deformable_points", 4),
        max_offset=config.get("max_offset", 2.0),
        base_offset_radius=config.get("base_offset_radius", 0.0),
        min_offset_spread=config.get("min_offset_spread", 0.0),
        gate_temperature=config.get("gate_temperature", 1.0),
        gate_min_spatial_std=config.get("gate_min_spatial_std", 0.0),
        use_adaptive_gate=config.get("gate_type") in {"adaptive", "semantic"},
        use_deformable_prototypes=config.get("deformable_head", True),
    )
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def select_pair(model, dataset, names, device):
    loader = DataLoader(dataset, settings.test_batch_size, shuffle=False, num_workers=0)
    records = []
    cursor = 0
    with torch.no_grad():
        for images, labels in loader:
            logits, _ = model(images.to(device))
            probabilities = logits.softmax(dim=1)
            confidence, predictions = probabilities.max(dim=1)
            maps = model.explanation_maps()
            evidence = maps["prototype_evidence"]
            activations = evidence.amax(dim=(2, 3))
            for local, (label, prediction, score) in enumerate(
                zip(labels.tolist(), predictions.cpu().tolist(), confidence.cpu().tolist())
            ):
                start = prediction * settings.concepts_per_class
                stop = start + settings.concepts_per_class
                contribution = model.last_layer.weight[prediction, start:stop] * activations[local, start:stop]
                prototype = start + int(contribution.argmax())
                peak = int(evidence[local, prototype].argmax())
                height, width = evidence.shape[-2:]
                row, col = divmod(peak, width)
                offsets = maps["offsets"][local, prototype, :, :, row, col]
                centered = offsets - offsets.mean(dim=0, keepdim=True)
                spread = centered.square().sum(dim=1).mean().sqrt().item()
                records.append({
                    "index": cursor + local,
                    "true": label,
                    "pred": prediction,
                    "confidence": score,
                    "sampling_spread": spread,
                })
            cursor += labels.numel()

    hard_errors = [
        row for row in records
        if row["true"] != row["pred"]
        and HARD_PAIRS.get(names[row["true"]]) == names[row["pred"]]
    ]
    errors = hard_errors or [row for row in records if row["true"] != row["pred"]]
    if not errors:
        raise RuntimeError("no misclassified test sample was found")
    # Prefer a geometrically informative case among genuine model errors.
    error = max(errors, key=lambda row: (row["sampling_spread"], row["confidence"]))
    correct = [
        row for row in records
        if row["true"] == error["true"] and row["pred"] == row["true"]
    ]
    if not correct:
        correct = [row for row in records if row["true"] == row["pred"]]
    correct = max(correct, key=lambda row: (row["sampling_spread"], row["confidence"]))
    return correct, error


def denormalize(image):
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (image.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def normalize_map(values):
    values = np.asarray(values, dtype=np.float32)
    return (values - values.min()) / (values.max() - values.min() + 1e-8)


def explain(model, dataset, record, names, prototype_dir, device):
    image, label = dataset[record["index"]]
    with torch.no_grad():
        logits, _ = model(image[None].to(device))
    maps = model.explanation_maps()
    evidence = maps["prototype_evidence"][0]
    activations = evidence.amax(dim=(1, 2))
    prediction = int(logits.argmax(dim=1))
    contribution = model.last_layer.weight[prediction] * activations
    start = prediction * settings.concepts_per_class
    stop = start + settings.concepts_per_class
    prototype = start + int(contribution[start:stop].argmax())
    proto_map = evidence[prototype]
    peak = int(proto_map.argmax())
    height, width = proto_map.shape
    row, col = divmod(peak, width)
    offsets = maps["offsets"][0, prototype, :, :, row, col].cpu().numpy()
    weights = maps["sampling_weights"][0, prototype, :, row, col].cpu().numpy()
    anchor_path = prototype_dir / f"prototype-img{prototype}.png"
    if not anchor_path.exists():
        raise FileNotFoundError(anchor_path)
    return {
        "image": denormalize(image),
        "gate": maps["gate_map"][0, 0].cpu().numpy(),
        "alpha": float(maps["alpha"][0, 0, 0, 0]),
        "evidence": proto_map.cpu().numpy(),
        "offsets": offsets,
        "weights": weights,
        "peak": (row, col),
        "grid": (height, width),
        "anchor": np.asarray(Image.open(anchor_path).convert("RGB")),
        "prototype": prototype,
        "true": names[int(label)],
        "pred": names[prediction],
        "confidence": float(logits.softmax(dim=1)[0, prediction]),
        "path": dataset.samples[record["index"]]["path"],
    }


def draw_case(axes, case, row_label):
    axes[0].imshow(case["image"])
    axes[0].set_title(
        f"{row_label}: input\ntrue={case['true']}, pred={case['pred']}", fontsize=8
    )

    axes[1].imshow(case["image"])
    axes[1].imshow(case["gate"], cmap="magma", alpha=0.58, vmin=0, vmax=1)
    axes[1].set_title(f"SG-Gate, alpha={case['alpha']:.3f}", fontsize=8)

    axes[2].imshow(case["image"])
    axes[2].imshow(normalize_map(case["evidence"]), cmap="viridis", alpha=0.58)
    height, width = case["grid"]
    row, col = case["peak"]
    image_height, image_width = case["image"].shape[:2]
    center_x = (col + 0.5) * image_width / width
    center_y = (row + 0.5) * image_height / height
    axes[2].scatter(center_x, center_y, marker="x", s=35, linewidth=1.5, c="white")
    for point, (offset, weight) in enumerate(zip(case["offsets"], case["weights"]), start=1):
        sample_y = (row + float(offset[0]) + 0.5) * image_height / height
        sample_x = (col + float(offset[1]) + 0.5) * image_width / width
        axes[2].plot([center_x, sample_x], [center_y, sample_y], color="white", linewidth=0.8)
        axes[2].scatter(
            sample_x, sample_y, s=28 + 45 * float(weight), facecolor="#D1495B",
            edgecolor="white", linewidth=0.7,
        )
    axes[2].set_title(f"Deformable evidence, p={case['prototype']}", fontsize=8)

    axes[3].imshow(case["anchor"])
    axes[3].set_title("Projected training-patch anchor", fontsize=8)
    for axis in axes:
        axis.axis("off")


def case_metadata(case):
    """Keep the rendered evidence traceable to exact model outputs."""
    row, col = case["peak"]
    height, width = case["grid"]
    return {
        "path": case["path"],
        "true": case["true"],
        "pred": case["pred"],
        "confidence": case["confidence"],
        "prototype": case["prototype"],
        "alpha": case["alpha"],
        "gate_mean": float(np.mean(case["gate"])),
        "gate_spatial_std": float(np.std(case["gate"])),
        "peak_grid_location": [row, col],
        "feature_grid_shape": [height, width],
        "offsets_feature_cells": np.asarray(case["offsets"]).tolist(),
        "sampling_locations_feature_grid": [
            [row + float(offset[0]), col + float(offset[1])]
            for offset in case["offsets"]
        ],
        "sampling_weights": np.asarray(case["weights"]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="nwpu_resisc45")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile = get_profile(args.dataset, args.split_seed)
    model = load_model(args.run_dir, profile, device)
    _, eval_transform, _ = build_transforms(settings.img_size)
    dataset = ManifestImageDataset(
        profile.data_path, profile.manifest_path, "test", eval_transform
    )
    names = {
        int(value): name
        for name, value in json.loads(
            (profile.manifest_dir / "class_to_idx.json").read_text()
        ).items()
    }
    correct_record, error_record = select_pair(model, dataset, names, device)
    prototype_dir = args.run_dir / "prototypes" / "epoch-29"
    cases = [
        explain(model, dataset, correct_record, names, prototype_dir, device),
        explain(model, dataset, error_record, names, prototype_dir, device),
    ]

    figure, axes = plt.subplots(2, 4, figsize=(10.0, 3.05))
    draw_case(axes[0], cases[0], "Correct")
    draw_case(axes[1], cases[1], "Error")
    figure.tight_layout(pad=0.35, h_pad=0.35, w_pad=0.3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight")
    figure.savefig(args.output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)
    summaries = [case_metadata(case) for case in cases]
    metadata = args.output.with_suffix(".json")
    metadata.write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
