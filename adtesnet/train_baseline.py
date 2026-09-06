#!/usr/bin/env python3
"""Train a reproducible TesNet baseline on a supported scene dataset."""

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import model as legacy_model
import push as legacy_push
from adtesnet import settings_rsicb as settings
from adtesnet.dataset_profiles import PROFILES, get_profile
from adtesnet.engine import run_epoch, unwrap
from adtesnet.scene_data import (
    ManifestImageDataset,
    build_transforms,
    make_weighted_sampler,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="resnet34")
    parser.add_argument("--dataset", choices=tuple(PROFILES), default="rsicb256")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed", type=int, default=None,
        help="Dataset split seed; NWPU defaults to --seed.",
    )
    parser.add_argument("--epochs", type=int, default=settings.num_train_epochs)
    parser.add_argument("--sampler-power", type=float, default=None,
                        help="Override class-balanced sampler power (0.5 is conservative, 1.0 is inverse frequency).")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_trainable(network, stage):
    groups = {
        "features": stage == "joint",
        "add_on_layers": stage in {"warm", "joint"},
        "prototype_vectors": stage in {"warm", "joint"},
        "last_layer": stage in {"joint", "last"},
    }
    for parameter in network.features.parameters():
        parameter.requires_grad = groups["features"]
    for parameter in network.add_on_layers.parameters():
        parameter.requires_grad = groups["add_on_layers"]
    network.prototype_vectors.requires_grad = groups["prototype_vectors"]
    for parameter in network.last_layer.parameters():
        parameter.requires_grad = groups["last_layer"]
    for name in ("sg_gate", "deformable_head"):
        module = getattr(network, name, None)
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad = stage in {"warm", "joint"}


def build_loaders(profile, seed, sampler_power=None):
    train_transform, eval_transform, push_transform = build_transforms(settings.img_size)
    common = (profile.data_path, profile.manifest_path)
    train_set = ManifestImageDataset(*common, "train", train_transform)
    val_set = ManifestImageDataset(*common, "val", eval_transform)
    test_set = ManifestImageDataset(*common, "test", eval_transform)
    push_set = ManifestImageDataset(*common, "train", push_transform)
    sampler = None
    if profile.weighted_sampling:
        sampler = make_weighted_sampler(train_set.targets, settings.sampler_power if sampler_power is None else sampler_power, seed)
    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {
        "num_workers": settings.num_workers,
        "pin_memory": True,
        "persistent_workers": settings.num_workers > 0,
    }
    return {
        "train": DataLoader(
            train_set, settings.train_batch_size, sampler=sampler,
            shuffle=sampler is None, generator=generator, **loader_kwargs
        ),
        "val": DataLoader(
            val_set, settings.test_batch_size, shuffle=False, **loader_kwargs
        ),
        "test": DataLoader(
            test_set, settings.test_batch_size, shuffle=False, **loader_kwargs
        ),
        "push": DataLoader(
            push_set, settings.train_push_batch_size, shuffle=False, **loader_kwargs
        ),
    }


def result_dict(result):
    return {
        "loss": result.loss,
        "accuracy": result.accuracy,
        "macro_f1": result.macro_f1,
        "per_class_accuracy": result.per_class_accuracy,
        "confusion_matrix": result.confusion_matrix,
    }


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    split_seed = args.split_seed
    if args.dataset == "nwpu_resisc45" and split_seed is None:
        split_seed = args.seed
    args.split_seed = split_seed
    profile = get_profile(args.dataset, split_seed)
    if not profile.manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {profile.manifest_path}. Run the matching preparation command."
        )
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_loaders(profile, args.seed, args.sampler_power)
    prototype_shape = (
        profile.num_classes * settings.concepts_per_class,
        settings.prototype_channels,
        1,
        1,
    )

    network = legacy_model.construct_TesNet(
        base_architecture=args.arch,
        pretrained=not args.no_pretrained,
        img_size=settings.img_size,
        prototype_shape=prototype_shape,
        num_classes=profile.num_classes,
        prototype_activation_function=settings.prototype_activation_function,
        add_on_layers_type=settings.add_on_layers_type,
    ).to(device)
    wrapped = torch.nn.DataParallel(network) if device.type == "cuda" else network

    joint_optimizer = torch.optim.Adam([
        {"params": network.features.parameters(), "lr": settings.joint_optimizer_lrs["features"], "weight_decay": 1e-3},
        {"params": network.add_on_layers.parameters(), "lr": settings.joint_optimizer_lrs["add_on_layers"], "weight_decay": 1e-3},
        {"params": network.prototype_vectors, "lr": settings.joint_optimizer_lrs["prototype_vectors"]},
        {"params": network.last_layer.parameters(), "lr": settings.last_layer_optimizer_lr},
    ])
    warm_optimizer = torch.optim.Adam([
        {"params": network.add_on_layers.parameters(), "lr": settings.warm_optimizer_lrs["add_on_layers"], "weight_decay": 1e-3},
        {"params": network.prototype_vectors, "lr": settings.warm_optimizer_lrs["prototype_vectors"]},
    ])
    scheduler = torch.optim.lr_scheduler.StepLR(
        joint_optimizer, step_size=settings.joint_lr_step_size, gamma=0.1
    )
    last_optimizer = torch.optim.Adam(
        network.last_layer.parameters(), lr=settings.last_layer_optimizer_lr
    )

    run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        PROJECT_ROOT / "runs" /
        f"{profile.name}-{args.arch}-{run_name}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2) + "\n", encoding="utf-8"
    )
    history_path = output_dir / "metrics.jsonl"
    best_score = -1.0
    epochs = 1 if args.smoke_test else args.epochs
    max_batches = 1 if args.smoke_test else None
    for epoch in range(epochs):
        stage = "warm" if epoch < settings.num_warm_epochs else "joint"
        set_trainable(network, stage)
        optimizer = warm_optimizer if stage == "warm" else joint_optimizer
        train_result = run_epoch(
            wrapped, loaders["train"], device, profile.num_classes,
            optimizer=optimizer, coefs=settings.coefs, max_batches=max_batches,
        )
        val_result = run_epoch(
            wrapped, loaders["val"], device, profile.num_classes,
            max_batches=max_batches,
        )
        if stage == "joint":
            scheduler.step()
        pushed = False
        if not args.smoke_test and epoch in settings.push_epochs:
            prototype_dir = output_dir / "prototypes"
            legacy_push.push_prototypes(
                loaders["push"],
                prototype_network_parallel=wrapped,
                class_specific=True,
                preprocess_input_function=__import__(
                    "util.preprocess", fromlist=["preprocess_input_function"]
                ).preprocess_input_function,
                prototype_layer_stride=1,
                root_dir_for_saving_prototypes=str(prototype_dir),
                epoch_number=epoch,
                prototype_img_filename_prefix="prototype-img",
                prototype_self_act_filename_prefix="prototype-self-act",
                proto_bound_boxes_filename_prefix="bb",
                save_prototype_class_identity=True,
            )
            set_trainable(network, "last")
            for _ in range(settings.last_layer_iterations):
                run_epoch(
                    wrapped, loaders["train"], device, profile.num_classes,
                    optimizer=last_optimizer, coefs=settings.coefs,
                )
            val_result = run_epoch(
                wrapped, loaders["val"], device, profile.num_classes
            )
            pushed = True
        record = {
            "epoch": epoch,
            "stage": stage,
            "prototype_push": pushed,
            "train": result_dict(train_result),
            "val": result_dict(val_result),
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(
            f"epoch={epoch:02d} stage={stage} "
            f"train_acc={train_result.accuracy:.4f} "
            f"val_acc={val_result.accuracy:.4f} val_macro_f1={val_result.macro_f1:.4f}"
        )
        score = val_result.macro_f1
        if score > best_score:
            best_score = score
            torch.save({
                "model_state": unwrap(wrapped).state_dict(),
                "arch": args.arch,
                "dataset": profile.name,
                "epoch": epoch,
                "val": result_dict(val_result),
                "class_to_idx": json.loads(
                    (profile.manifest_dir / "class_to_idx.json").read_text()
                ),
            }, output_dir / "best.pt")
        if args.smoke_test:
            break

    checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    unwrap(wrapped).load_state_dict(checkpoint["model_state"])
    test_result = run_epoch(
        wrapped, loaders["test"], device, profile.num_classes,
        max_batches=max_batches,
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps(result_dict(test_result), indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"test_acc={test_result.accuracy:.4f} "
        f"test_macro_f1={test_result.macro_f1:.4f} output={output_dir}"
    )


if __name__ == "__main__":
    main()
