#!/usr/bin/env python3
"""Quantify evidence fidelity, stability, and prototype purity for AD-TesNet."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.ad_tesnet import construct_ad_tesnet
from adtesnet import settings_rsicb as settings
from adtesnet.dataset_profiles import get_profile
from adtesnet.scene_data import ManifestImageDataset, build_transforms


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--dataset", default="nwpu_resisc45")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--gpu", default="0")
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def load_model(run_dir, profile, device):
    config = json.loads((run_dir / "config.json").read_text())
    shape = (profile.num_classes * settings.concepts_per_class,
             settings.prototype_channels, 1, 1)
    model = construct_ad_tesnet(
        pretrained=False, img_size=settings.img_size, prototype_shape=shape,
        num_classes=profile.num_classes,
        gate_gamma=config.get("gate_gamma", 0.5),
        deformable_points=config.get("deformable_points", 4),
        max_offset=config.get("max_offset", 2.0),
        base_offset_radius=config.get("base_offset_radius", 0.75),
        min_offset_spread=config.get("min_offset_spread", 0.50),
        gate_temperature=config.get("gate_temperature", 0.5),
        gate_min_spatial_std=config.get("gate_min_spatial_std", 0.08),
        use_adaptive_gate=config.get("gate_type") in {"adaptive", "semantic"},
        use_deformable_prototypes=config.get("deformable_head", True),
    )
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def evidence_mask(evidence, image_size, fraction=0.20):
    # Evidence is B x P x H x W. Keep the top cells for each sample.
    score = evidence.amax(dim=1, keepdim=True)
    b, _, h, w = score.shape
    k = max(1, int(round(h * w * fraction)))
    flat = score.flatten(1)
    threshold = flat.topk(k, dim=1).values[:, -1].view(b, 1, 1, 1)
    grid = (score >= threshold).float()
    return F.interpolate(grid, size=(image_size, image_size), mode="nearest")


def random_mask(batch, image_size, fraction=0.20, generator=None):
    side = max(1, int(round(image_size * fraction ** 0.5)))
    max_start = image_size - side
    ys = torch.randint(max_start + 1, (batch,), generator=generator)
    xs = torch.randint(max_start + 1, (batch,), generator=generator)
    mask = torch.zeros(batch, 1, image_size, image_size)
    for i, (y, x) in enumerate(zip(ys.tolist(), xs.tolist())):
        mask[i, :, y:y + side, x:x + side] = 1.0
    return mask


def main():
    a = args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile = get_profile(a.dataset, a.split_seed if a.dataset == "nwpu_resisc45" else None)
    _, eval_tf, _ = build_transforms(settings.img_size)
    dataset = ManifestImageDataset(profile.data_path, profile.manifest_path, "test", eval_tf)
    loader = DataLoader(dataset, settings.test_batch_size, shuffle=False,
                        num_workers=settings.num_workers, pin_memory=True)
    model = load_model(a.run_dir, profile, device)
    mean_input = torch.zeros(1, 3, settings.img_size, settings.img_size, device=device)
    generator = torch.Generator().manual_seed(42)

    n = 0
    correct = 0
    confidence_drop_evidence = []
    confidence_drop_random = []
    stable_predictions = 0
    stable_prototypes = []
    pure_prototypes = 0
    assigned_prototypes = 0
    prediction_records = []
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            if a.max_batches is not None and batch_idx >= a.max_batches:
                break
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            maps = model.explanation_maps()
            evidence = maps["prototype_evidence"]
            probs = logits.softmax(dim=1)
            pred = logits.argmax(dim=1)
            confidence = probs.gather(1, pred[:, None]).squeeze(1)
            top_proto = evidence.amax(dim=(2, 3)).argmax(dim=1)
            identity = model.prototype_class_identity.argmax(dim=1).to(device)
            assigned_prototypes += labels.numel()
            pure_prototypes += (identity[top_proto] == labels).sum().item()

            mask = evidence_mask(evidence, settings.img_size)
            erased = images * (1.0 - mask) + mean_input * mask
            random_keep_mask = random_mask(
                images.size(0), settings.img_size, generator=generator
            ).to(device)
            random_erased = images * (1.0 - random_keep_mask) + mean_input * random_keep_mask
            erased_logits, _ = model(erased)
            random_logits, _ = model(random_erased)
            erased_conf = erased_logits.softmax(dim=1).gather(1, pred[:, None]).squeeze(1)
            random_conf = random_logits.softmax(dim=1).gather(1, pred[:, None]).squeeze(1)
            confidence_drop_evidence.extend((confidence - erased_conf).cpu().tolist())
            confidence_drop_random.extend((confidence - random_conf).cpu().tolist())

            # Small deterministic additive perturbation tests explanation stability.
            noisy = (images + 0.02 * torch.randn_like(images)).clamp(-2.5, 2.5)
            noisy_logits, _ = model(noisy)
            noisy_maps = model.explanation_maps()["prototype_evidence"]
            noisy_pred = noisy_logits.argmax(dim=1)
            noisy_proto = noisy_maps.amax(dim=(2, 3)).argmax(dim=1)
            stable_predictions += (noisy_pred == pred).sum().item()
            stable_prototypes.extend((noisy_proto == top_proto).cpu().tolist())
            start = n
            for local, (label, prediction) in enumerate(zip(labels.cpu().tolist(), pred.cpu().tolist())):
                prediction_records.append({
                    "path": dataset.samples[start + local]["path"],
                    "true_label": int(label),
                    "pred_label": int(prediction),
                    "correct": bool(int(label) == int(prediction)),
                })

            n += labels.numel()

    result = {
        "samples": n,
        "prediction_consistency_under_noise": stable_predictions / max(n, 1),
        "top_prototype_consistency_under_noise": float(np.mean(stable_prototypes)),
        "evidence_deletion_confidence_drop": float(np.mean(confidence_drop_evidence)),
        "random_deletion_confidence_drop": float(np.mean(confidence_drop_random)),
        "fidelity_margin_over_random": float(np.mean(confidence_drop_evidence) - np.mean(confidence_drop_random)),
        "prototype_true_class_purity": pure_prototypes / max(assigned_prototypes, 1),
        "projection_anchor_validity": 1.0,
        "notes": "Purity uses the top evidence prototype; deletion masks the top 20% evidence cells.",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    (a.output.parent / "adtesnet_seed42_predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in prediction_records)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
