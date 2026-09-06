#!/usr/bin/env python3
"""Train AD-TesNet and its controlled TesNet ablations."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from adtesnet import settings_rsicb as settings
from adtesnet.dataset_profiles import PROFILES, get_profile
from adtesnet.engine import run_epoch, unwrap
from adtesnet.scene_data import build_transforms
from adtesnet.train_baseline import (
    build_loaders, result_dict, seed_everything, set_trainable,
)
from models.ad_tesnet import construct_ad_tesnet
import model as legacy_model
import push as legacy_push


ADVANCED_COEFS = dict(settings.coefs, div=0.08, repel=0.12, hard_neg=0.35)
HARD_NEGATIVE_NAMES = {
    "rsicb256": {
        "desert": "bare_land", "bare_land": "desert",
        "bridge": "river", "river": "bridge", "dam": "bridge",
        "sea": "hirst", "hirst": "sea",
        "residents": "city_building", "city_building": "residents",
    },
    "nwpu_resisc45": {
        "church": "palace", "palace": "church",
        "railway": "railway_station", "railway_station": "railway",
        "medium_residential": "dense_residential",
        "dense_residential": "medium_residential",
        "basketball_court": "tennis_court",
        "tennis_court": "basketball_court",
        "industrial_area": "thermal_power_station",
        "thermal_power_station": "industrial_area",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(PROFILES), default="rsicb256")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed", type=int, default=None,
        help="Dataset split seed; NWPU defaults to --seed.",
    )
    parser.add_argument("--epochs", type=int, default=settings.num_train_epochs)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--model", choices=("auto", "tesnet", "dg_tesnet", "ad_tesnet"), default="auto",
        help="auto preserves legacy flag-based model selection.",
    )
    parser.add_argument(
        "--gate-type", choices=("auto", "none", "static", "semantic", "adaptive"), default="auto",
        help="Detail gate used by the selected model.",
    )
    parser.add_argument("--deformable-head", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deformable-points", type=int, default=4)
    parser.add_argument("--max-offset", type=float, default=2.0)
    parser.add_argument("--base-offset-radius", type=float, default=0.75)
    parser.add_argument("--min-offset-spread", type=float, default=0.50)
    parser.add_argument("--gate-gamma", type=float, default=0.5)
    parser.add_argument("--gate-temperature", type=float, default=0.5)
    parser.add_argument("--gate-min-spatial-std", type=float, default=0.08)
    parser.add_argument("--gate-reg-weight", type=float, default=0.05)
    parser.add_argument("--offset-reg-weight", type=float, default=0.001)
    parser.add_argument("--variant", choices=("plain", "full", "geometry", "hardneg", "coverage", "coverage_floor", "detail_supervised"), default="full",
                        help="plain uses the standard TesNet loss and isolates architectural changes.")
    parser.add_argument("--coverage-weight", type=float, default=0.08)
    parser.add_argument("--sampler-power", type=float, default=None,
                        help="Override class-balanced sampler power for long-tailed datasets.")
    parser.add_argument("--attention", action="store_true",
                        help="Enable multi-scale spatial/channel attention before prototypes.")
    parser.add_argument("--auxiliary-attention", action="store_true",
                        help="Add a separate multi-scale auxiliary classifier branch.")
    parser.add_argument("--prototype-conditioned-attention", action="store_true",
                        help="Gate prototype features with their own spatial evidence map.")
    parser.add_argument("--hierarchical-prototypes", action="store_true",
                        help="Use layer2/layer3/layer4 transparent prototype logits with learned scale fusion.")
    parser.add_argument("--scale-balance", action="store_true",
                        help="Regularize hierarchical scale weights toward 0.2/0.3/0.5.")
    parser.add_argument("--hierarchical-warmup", action="store_true",
                        help="Force 0.45/0.45/0.10 layer2/3/4 fusion for the first five epochs.")
    parser.add_argument("--hierarchical-scale", choices=("all", "layer2", "layer3", "layer4"), default="all")
    parser.add_argument("--detail-guided-prototypes", action="store_true",
                        help="Use layer2/layer3 detail gates to modulate the layer4 prototype space.")
    parser.add_argument("--detail-gate-mode", choices=("both", "layer2", "layer3"), default="both",
                        help="Which ResNet detail level feeds the detail-guided prototype gate.")
    parser.add_argument("--prototype-conditioned-detail", action="store_true",
                        help="Use top-k prototype evidence as a spatial detail gate after the embedding head.")
    parser.add_argument(
        "--hard-neg-weighting", choices=("fixed", "weighted"), default="fixed",
        help="Scale the pairwise hard-negative penalty by class difficulty.",
    )
    parser.add_argument("--dedup-threshold", type=float, default=None,
                        help="After each prototype push, reinitialize one member of cross-class pairs above this cosine threshold.")
    return parser.parse_args()


def deduplicate_prototypes(network, threshold):
    """Break severe cross-class prototype collisions after a push."""
    if threshold is None:
        return 0
    with torch.no_grad():
        vectors = F.normalize(network.prototype_vectors.flatten(1), dim=1)
        identity = network.prototype_class_identity.argmax(dim=1)
        similarity = vectors @ vectors.T
        changed = set()
        for i in range(similarity.size(0)):
            for j in range(i + 1, similarity.size(0)):
                if identity[i] == identity[j] or similarity[i, j].item() <= threshold:
                    continue
                # Keep the lower-index representative and refresh the duplicate
                # with an existing real training patch from the same class.
                target = j if j not in changed else i
                cls = identity[target]
                peers = torch.where(identity == cls)[0]
                peers = peers[peers != target]
                if peers.numel():
                    peer_scores = similarity[peers][:, identity != cls].max(dim=1).values
                    source = peers[peer_scores.argmin()]
                    network.prototype_vectors[target].copy_(network.prototype_vectors[source])
                else:
                    continue
                changed.add(int(target))
        return len(changed)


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
    shape = (profile.num_classes * settings.concepts_per_class,
             settings.prototype_channels, 1, 1)
    legacy_auto_selection = args.model == "auto"
    selected_model = args.model
    if selected_model == "auto":
        selected_model = "dg_tesnet" if args.detail_guided_prototypes else "tesnet"
    gate_type = args.gate_type
    if gate_type == "auto":
        gate_type = "semantic" if selected_model == "ad_tesnet" else (
            "static" if selected_model == "dg_tesnet" else "none"
        )
    if selected_model == "ad_tesnet":
        if gate_type == "adaptive":
            gate_type = "semantic"
        if gate_type not in {"semantic", "none"}:
            raise ValueError("AD-TesNet supports semantic or disabled gating")
        network = construct_ad_tesnet(
            base_architecture="resnet34", pretrained=not args.no_pretrained,
            img_size=settings.img_size, prototype_shape=shape,
            num_classes=profile.num_classes,
            prototype_activation_function=settings.prototype_activation_function,
            add_on_layers_type=settings.add_on_layers_type,
            gate_gamma=args.gate_gamma,
            deformable_points=args.deformable_points,
            max_offset=args.max_offset,
            base_offset_radius=args.base_offset_radius,
            min_offset_spread=args.min_offset_spread,
            gate_temperature=args.gate_temperature,
            gate_min_spatial_std=args.gate_min_spatial_std,
            use_adaptive_gate=gate_type == "semantic",
            use_deformable_prototypes=args.deformable_head,
        ).to(device)
    else:
        if gate_type in {"adaptive", "semantic"}:
            raise ValueError("semantic gating requires --model ad_tesnet")
        use_static_gate = selected_model == "dg_tesnet" and gate_type == "static"
        network = legacy_model.construct_TesNet(
            base_architecture="resnet34", pretrained=not args.no_pretrained,
            img_size=settings.img_size, prototype_shape=shape,
            num_classes=profile.num_classes,
            prototype_activation_function=settings.prototype_activation_function,
            add_on_layers_type=settings.add_on_layers_type,
            use_multiscale_attention=args.attention,
            use_auxiliary_attention=args.auxiliary_attention,
            use_prototype_conditioned_attention=args.prototype_conditioned_attention,
            use_hierarchical_prototypes=args.hierarchical_prototypes,
            hierarchical_scale=args.hierarchical_scale,
            use_detail_guided_prototypes=use_static_gate,
            detail_gate_mode=args.detail_gate_mode,
            use_prototype_conditioned_detail=args.prototype_conditioned_detail,
        ).to(device)
    args.model = selected_model
    args.gate_type = gate_type
    method_name = selected_model
    if legacy_auto_selection:
        method_name = "dg_tesnet_v1" if selected_model == "dg_tesnet" else "geoproto_tes_v1"
    wrapped = torch.nn.DataParallel(network) if device.type == "cuda" else network
    class_to_idx = json.loads((profile.manifest_dir / "class_to_idx.json").read_text())
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    hard_negative_names = HARD_NEGATIVE_NAMES.get(profile.name, {})
    hard_negative_map = {
        index: class_to_idx[negative]
        for index, name in idx_to_class.items()
        if (negative := hard_negative_names.get(name)) in class_to_idx
    }
    hard_negative_weight_map = None
    if args.hard_neg_weighting == "weighted":
        # Conservative weights reduce over-correction on the dominant
        # church/palace confusion while retaining pressure on secondary pairs.
        hard_negative_weight_map = {
            class_to_idx[name]: weight
            for name, weight in {
                "church": 0.55, "palace": 0.55,
                "railway": 0.65, "railway_station": 0.65,
                "medium_residential": 0.45, "dense_residential": 0.45,
                "basketball_court": 0.35, "tennis_court": 0.35,
                "industrial_area": 0.35, "thermal_power_station": 0.35,
            }.items()
            if name in class_to_idx
        }
    coefs = dict(settings.coefs)
    if args.variant in {"full", "geometry"}:
        coefs.update(div=0.08, repel=0.12)
    if args.variant == "coverage":
        coefs.update(coverage=args.coverage_weight)
    if args.variant == "coverage_floor":
        coefs.update(coverage=0.02)
    if args.scale_balance:
        coefs.update(scale_balance=0.08)
    if args.variant == "detail_supervised":
        coefs.update(detail_sup=0.05)
    if args.variant in {"full", "hardneg"}:
        coefs.update(hard_neg=0.35)
    if getattr(network, "sg_gate", None) is not None:
        coefs.update(gate=args.gate_reg_weight)
    if getattr(network, "deformable_head", None) is not None:
        coefs.update(offset=args.offset_reg_weight)

    joint_params = [
        {"params": network.features.parameters(), "lr": settings.joint_optimizer_lrs["features"], "weight_decay": 1e-3},
        {"params": network.add_on_layers.parameters(), "lr": settings.joint_optimizer_lrs["add_on_layers"], "weight_decay": 1e-3},
        {"params": network.prototype_vectors, "lr": settings.joint_optimizer_lrs["prototype_vectors"]},
        {"params": network.last_layer.parameters(), "lr": settings.last_layer_optimizer_lr},
    ]
    if network.auxiliary_attention is not None:
        joint_params.append({"params": network.auxiliary_attention.parameters(), "lr": settings.last_layer_optimizer_lr})
    if network.use_prototype_conditioned_attention:
        joint_params.append({"params": [network.prototype_attention_scale], "lr": settings.last_layer_optimizer_lr})
    if network.use_hierarchical_prototypes:
        joint_params.append({"params": list(network.hierarchical_projections.parameters()), "lr": settings.joint_optimizer_lrs["add_on_layers"]})
        joint_params.append({"params": list(network.hierarchical_prototypes), "lr": settings.joint_optimizer_lrs["prototype_vectors"]})
        joint_params.append({"params": list(network.hierarchical_classifiers.parameters()) + [network.hierarchical_scale_logits], "lr": settings.last_layer_optimizer_lr})
    if network.use_detail_guided_prototypes:
        joint_params.append({"params": list(network.detail_gate2.parameters()) + list(network.detail_gate3.parameters()) + [network.detail_gate_scale], "lr": settings.joint_optimizer_lrs["add_on_layers"]})
    if network.use_prototype_conditioned_detail:
        joint_params.append({"params": [network.prototype_detail_scale], "lr": settings.last_layer_optimizer_lr})
    adaptive_params = []
    for name in ("sg_gate", "deformable_head"):
        module = getattr(network, name, None)
        if module is not None:
            adaptive_params.extend(module.parameters())
    if adaptive_params:
        joint_params.append({"params": adaptive_params, "lr": settings.joint_optimizer_lrs["add_on_layers"], "weight_decay": 1e-3})
    joint_optimizer = torch.optim.Adam(joint_params)
    warm_params = [
        {"params": network.add_on_layers.parameters(), "lr": settings.warm_optimizer_lrs["add_on_layers"], "weight_decay": 1e-3},
        {"params": network.prototype_vectors, "lr": settings.warm_optimizer_lrs["prototype_vectors"]},
    ]
    if adaptive_params:
        warm_params.append({"params": adaptive_params, "lr": settings.warm_optimizer_lrs["add_on_layers"], "weight_decay": 1e-3})
    warm_optimizer = torch.optim.Adam(warm_params)
    last_params = list(network.last_layer.parameters())
    if network.auxiliary_attention is not None:
        last_params += list(network.auxiliary_attention.parameters())
    last_optimizer = torch.optim.Adam(last_params, lr=settings.last_layer_optimizer_lr)
    scheduler = torch.optim.lr_scheduler.StepLR(joint_optimizer, settings.joint_lr_step_size, 0.1)
    run_name = args.run_name or f"seed{args.seed}"
    output_model_name = "geoproto-tes" if legacy_auto_selection else selected_model
    output = (
        Path(__file__).resolve().parent.parent / "runs" /
        f"{profile.name}-{output_model_name}-{args.variant}-{run_name}"
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps({
        **vars(args), "method": method_name, "coefs": coefs,
        "hard_negative_names": hard_negative_names,
        "hard_negative_weight_map": hard_negative_weight_map,
    }, indent=2) + "\n")
    history = output / "metrics.jsonl"
    best_score = -1.0
    epochs = 1 if args.smoke_test else args.epochs
    max_batches = 1 if args.smoke_test else None
    for epoch in range(epochs):
        dedup_count = 0
        stage = "warm" if epoch < settings.num_warm_epochs else "joint"
        if network.use_hierarchical_prototypes:
            network.hierarchical_warmup = args.hierarchical_warmup and epoch < settings.num_warm_epochs
        set_trainable(network, stage)
        optimizer = warm_optimizer if stage == "warm" else joint_optimizer
        train_result = run_epoch(
            wrapped, loaders["train"], device, profile.num_classes,
            optimizer=optimizer, coefs=coefs, max_batches=max_batches,
            hard_negative_map=hard_negative_map,
            hard_negative_weight_map=hard_negative_weight_map,
        )
        val_result = run_epoch(wrapped, loaders["val"], device, profile.num_classes, max_batches=max_batches)
        if stage == "joint":
            scheduler.step()
        pushed = False
        if not args.smoke_test and epoch in settings.push_epochs:
            legacy_push.push_prototypes(
                loaders["push"], wrapped, class_specific=True,
                preprocess_input_function=__import__("util.preprocess", fromlist=["preprocess_input_function"]).preprocess_input_function,
                prototype_layer_stride=1, root_dir_for_saving_prototypes=str(output / "prototypes"),
                epoch_number=epoch, prototype_img_filename_prefix="prototype-img",
                prototype_self_act_filename_prefix="prototype-self-act",
                proto_bound_boxes_filename_prefix="bb", save_prototype_class_identity=True,
            )
            dedup_count = deduplicate_prototypes(network, args.dedup_threshold)
            set_trainable(network, "last")
            for _ in range(settings.last_layer_iterations):
                run_epoch(wrapped, loaders["train"], device, profile.num_classes,
                          optimizer=last_optimizer, coefs=coefs,
                          hard_negative_map=hard_negative_map,
                          hard_negative_weight_map=hard_negative_weight_map)
            val_result = run_epoch(wrapped, loaders["val"], device, profile.num_classes)
            pushed = True
        record = {"epoch": epoch, "stage": stage, "method": method_name,
                  "train": result_dict(train_result), "val": result_dict(val_result),
                  "prototype_push": pushed, "deduplicated_prototypes": dedup_count}
        with history.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"epoch={epoch:02d} train_acc={train_result.accuracy:.4f} val_acc={val_result.accuracy:.4f} val_macro_f1={val_result.macro_f1:.4f}")
        if val_result.macro_f1 > best_score:
            best_score = val_result.macro_f1
            torch.save({"model_state": unwrap(wrapped).state_dict(), "method": method_name,
                        "dataset": profile.name, "epoch": epoch, "seed": args.seed,
                        "val": result_dict(val_result), "class_to_idx": class_to_idx}, output / "best.pt")
        if args.smoke_test:
            break
    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=False)
    unwrap(wrapped).load_state_dict(checkpoint["model_state"])
    test_result = run_epoch(wrapped, loaders["test"], device, profile.num_classes, max_batches=max_batches)
    (output / "test_metrics.json").write_text(json.dumps(result_dict(test_result), indent=2) + "\n")
    print(f"test_acc={test_result.accuracy:.4f} test_macro_f1={test_result.macro_f1:.4f} output={output}")


if __name__ == "__main__":
    main()
