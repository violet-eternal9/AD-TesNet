#!/usr/bin/env python3
"""Train one control experiment with a reproducible scene-data protocol."""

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

import push as legacy_push
from adtesnet import settings_rsicb as settings
from adtesnet.control_models import ResNet34Baseline, construct_protopnet
from adtesnet.dataset_profiles import PROFILES, get_profile
from adtesnet.engine import run_classifier_epoch, run_prototype_epoch, unwrap
from adtesnet.scene_data import ManifestImageDataset, build_transforms, make_weighted_sampler


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("resnet34", "protopnet"), required=True)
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


def build_loaders(profile, seed, sampler_power=None):
    train_tf, eval_tf, push_tf = build_transforms(settings.img_size)
    common = (profile.data_path, profile.manifest_path)
    train = ManifestImageDataset(*common, "train", train_tf)
    val = ManifestImageDataset(*common, "val", eval_tf)
    test = ManifestImageDataset(*common, "test", eval_tf)
    push = ManifestImageDataset(*common, "train", push_tf)
    kwargs = {"num_workers": settings.num_workers, "pin_memory": True,
              "persistent_workers": settings.num_workers > 0}
    sampler = make_weighted_sampler(train.targets, settings.sampler_power if sampler_power is None else sampler_power, seed) if profile.weighted_sampling else None
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(train, settings.train_batch_size, sampler=sampler,
                            shuffle=sampler is None, generator=generator, **kwargs),
        "val": DataLoader(val, settings.test_batch_size, shuffle=False, **kwargs),
        "test": DataLoader(test, settings.test_batch_size, shuffle=False, **kwargs),
        "push": DataLoader(push, settings.train_push_batch_size, shuffle=False, **kwargs),
    }


def result_dict(result):
    return {"loss": result.loss, "accuracy": result.accuracy,
            "macro_f1": result.macro_f1,
            "per_class_accuracy": result.per_class_accuracy,
            "confusion_matrix": result.confusion_matrix}


def set_proto_trainable(network, stage):
    for parameter in network.features.parameters():
        parameter.requires_grad = stage == "joint"
    for parameter in network.add_on_layers.parameters():
        parameter.requires_grad = stage in {"warm", "joint"}
    network.prototype_vectors.requires_grad = stage in {"warm", "joint"}
    for parameter in network.last_layer.parameters():
        parameter.requires_grad = stage in {"joint", "last"}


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
            f"Missing {profile.manifest_path}; prepare the selected dataset first"
        )
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_loaders(profile, args.seed, args.sampler_power)
    pretrained = not args.no_pretrained
    prototype_shape = (profile.num_classes * settings.concepts_per_class,
                       settings.prototype_channels, 1, 1)

    if args.method == "resnet34":
        network = ResNet34Baseline(profile.num_classes, pretrained=pretrained).to(device)
        wrapped = network
        optimizer = torch.optim.Adam([
            {"params": network.features.parameters(), "lr": settings.joint_optimizer_lrs["features"], "weight_decay": 1e-3},
            {"params": network.classifier.parameters(), "lr": settings.last_layer_optimizer_lr},
        ])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, settings.joint_lr_step_size, 0.1)
        epoch_fn = run_classifier_epoch
    else:
        network = construct_protopnet(
            profile.num_classes, prototype_shape, settings.img_size, pretrained,
            settings.prototype_activation_function, settings.add_on_layers_type,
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
        last_optimizer = torch.optim.Adam(network.last_layer.parameters(), lr=settings.last_layer_optimizer_lr)
        scheduler = torch.optim.lr_scheduler.StepLR(joint_optimizer, settings.joint_lr_step_size, 0.1)
        epoch_fn = run_prototype_epoch

    run_name = args.run_name or f"seed{args.seed}"
    output = PROJECT_ROOT / "runs" / f"{profile.name}-{args.method}-{run_name}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")
    history = output / "metrics.jsonl"
    best_score = -1.0
    epochs = 1 if args.smoke_test else args.epochs
    max_batches = 1 if args.smoke_test else None

    for epoch in range(epochs):
        pushed = False
        if args.method == "resnet34":
            train_result = epoch_fn(network, loaders["train"], device, profile.num_classes, optimizer=optimizer, max_batches=max_batches)
            val_result = epoch_fn(network, loaders["val"], device, profile.num_classes, max_batches=max_batches)
            scheduler.step()
        else:
            stage = "warm" if epoch < settings.num_warm_epochs else "joint"
            set_proto_trainable(network, stage)
            active_optimizer = warm_optimizer if stage == "warm" else joint_optimizer
            train_result = epoch_fn(wrapped, loaders["train"], device, profile.num_classes,
                                    optimizer=active_optimizer, coefs=settings.coefs, max_batches=max_batches)
            val_result = epoch_fn(wrapped, loaders["val"], device, profile.num_classes, max_batches=max_batches)
            if stage == "joint":
                scheduler.step()
            if not args.smoke_test and epoch in settings.push_epochs:
                legacy_push.push_prototypes(
                    loaders["push"], wrapped, class_specific=True,
                    preprocess_input_function=__import__("util.preprocess", fromlist=["preprocess_input_function"]).preprocess_input_function,
                    prototype_layer_stride=1,
                    root_dir_for_saving_prototypes=str(output / "prototypes"), epoch_number=epoch,
                    prototype_img_filename_prefix="prototype-img",
                    prototype_self_act_filename_prefix="prototype-self-act",
                    proto_bound_boxes_filename_prefix="bb",
                    save_prototype_class_identity=True,
                )
                set_proto_trainable(network, "last")
                for _ in range(settings.last_layer_iterations):
                    epoch_fn(wrapped, loaders["train"], device, profile.num_classes,
                             optimizer=last_optimizer, coefs=settings.coefs)
                val_result = epoch_fn(wrapped, loaders["val"], device, profile.num_classes)
                pushed = True

        record = {"epoch": epoch, "method": args.method, "seed": args.seed,
                  "prototype_push": pushed, "train": result_dict(train_result),
                  "val": result_dict(val_result)}
        with history.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"epoch={epoch:02d} method={args.method} train_acc={train_result.accuracy:.4f} "
              f"val_acc={val_result.accuracy:.4f} val_macro_f1={val_result.macro_f1:.4f}")
        if val_result.macro_f1 > best_score:
            best_score = val_result.macro_f1
            torch.save({"model_state": unwrap(wrapped).state_dict(), "method": args.method,
                        "dataset": profile.name, "epoch": epoch, "seed": args.seed,
                        "val": result_dict(val_result),
                        "class_to_idx": json.loads((profile.manifest_dir / "class_to_idx.json").read_text())},
                       output / "best.pt")
        if args.smoke_test:
            break

    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=False)
    unwrap(wrapped).load_state_dict(checkpoint["model_state"])
    test_result = epoch_fn(wrapped if args.method == "protopnet" else network,
                           loaders["test"], device, profile.num_classes, max_batches=max_batches)
    (output / "test_metrics.json").write_text(json.dumps(result_dict(test_result), indent=2) + "\n", encoding="utf-8")
    print(f"test_acc={test_result.accuracy:.4f} test_macro_f1={test_result.macro_f1:.4f} output={output}")


if __name__ == "__main__":
    main()
