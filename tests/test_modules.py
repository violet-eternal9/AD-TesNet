#!/usr/bin/env python3
"""Forward/backward contract test for AD-TesNet modules."""

import argparse
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.ad_tesnet import construct_ad_tesnet


def check_gradients(module, prefix):
    checked = 0
    nonzero = 0
    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise AssertionError(f"{prefix}.{name}: gradient is None")
        if not torch.isfinite(parameter.grad).all():
            raise AssertionError(f"{prefix}.{name}: gradient contains NaN/Inf")
        checked += 1
        nonzero += int(parameter.grad.abs().sum().item() > 0)
    if checked == 0:
        raise AssertionError(f"{prefix}: no trainable parameters checked")
    return checked, nonzero


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(7)

    batch_size = 4
    num_classes = 5
    concepts_per_class = 3
    prototype_channels = 64
    model = construct_ad_tesnet(
        pretrained=False,
        img_size=224,
        prototype_shape=(num_classes * concepts_per_class, prototype_channels, 1, 1),
        num_classes=num_classes,
        deformable_points=4,
        base_offset_radius=0.75,
        min_offset_spread=0.50,
        gate_temperature=0.5,
        prototype_chunk_size=5,
    ).to(device).train()
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    labels = torch.arange(batch_size, device=device) % num_classes
    logits, min_distances = model(images)
    maps = model.explanation_maps()

    expected = {
        "logits": (batch_size, num_classes),
        "min_distances": (batch_size, num_classes * concepts_per_class),
        "gate_map": (batch_size, 1, 7, 7),
        "alpha": (batch_size, 1, 1, 1),
        "prototype_evidence": (batch_size, num_classes * concepts_per_class, 7, 7),
        "offsets": (batch_size, num_classes * concepts_per_class, 4, 2, 7, 7),
        "sampling_weights": (batch_size, num_classes * concepts_per_class, 4, 7, 7),
    }
    actual = {"logits": tuple(logits.shape), "min_distances": tuple(min_distances.shape)}
    actual.update({name: tuple(value.shape) for name, value in maps.items()})
    for name, shape in expected.items():
        if actual[name] != shape:
            raise AssertionError(f"{name}: expected {shape}, got {actual[name]}")
    if not torch.allclose(maps["sampling_weights"].sum(dim=2), torch.ones_like(maps["sampling_weights"][:, :, 0]), atol=1e-5):
        raise AssertionError("sampling weights do not sum to one")
    physical_bound = model.deformable_head.max_offset + model.deformable_head.base_offset_radius
    if maps["offsets"].abs().max() > physical_bound + 1e-6:
        raise AssertionError("offset exceeds configured physical range")
    centered = maps["offsets"] - maps["offsets"].mean(dim=2, keepdim=True)
    spread = centered.square().sum(dim=3).mean(dim=2).sqrt().mean()
    if spread < 0.49:
        raise AssertionError(f"sampling points collapsed: spread={spread.item():.6f}")

    gate_reg = model.sg_gate.regularization()
    offset_reg = model.deformable_head.regularization()
    loss = F.cross_entropy(logits, labels) + 0.05 * gate_reg + 0.001 * offset_reg
    if not math.isfinite(loss.item()):
        raise AssertionError("loss is not finite")
    loss.backward()
    gate_checked, gate_nonzero = check_gradients(model.sg_gate, "sg_gate")
    offset_checked, offset_nonzero = check_gradients(model.deformable_head, "deformable_head")

    print(f"device={device}")
    print(f"input={tuple(images.shape)} logits={tuple(logits.shape)} distances={tuple(min_distances.shape)}")
    print(f"gate_map={tuple(maps['gate_map'].shape)} alpha_range=({maps['alpha'].min().item():.6f}, {maps['alpha'].max().item():.6f})")
    print(f"prototype_evidence={tuple(maps['prototype_evidence'].shape)}")
    print(f"offsets={tuple(maps['offsets'].shape)} offset_abs_max={maps['offsets'].abs().max().item():.6f}")
    print(f"offset_spread={spread.item():.6f} gate_spatial_std={maps['gate_map'].flatten(1).std(dim=1).mean().item():.6f}")
    print(f"loss={loss.item():.6f} gate_reg={gate_reg.item():.8f} offset_reg={offset_reg.item():.8f}")
    print(f"gate_gradients=finite:{gate_checked} nonzero:{gate_nonzero}")
    print(f"offset_gradients=finite:{offset_checked} nonzero:{offset_nonzero}")
    print("AD_TESNET_MODULE_TEST=PASS")


if __name__ == "__main__":
    main()
