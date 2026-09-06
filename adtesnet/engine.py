"""Training and evaluation engine for TesNet-style models."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    macro_f1: float
    per_class_accuracy: list
    confusion_matrix: list


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def _classification_metrics(confusion):
    confusion = confusion.float()
    support = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)
    true_positive = confusion.diag()
    class_accuracy = true_positive / support.clamp_min(1)
    precision = true_positive / predicted.clamp_min(1)
    recall = class_accuracy
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    valid = support > 0
    macro_f1 = f1[valid].mean().item()
    accuracy = true_positive.sum().item() / support.sum().clamp_min(1).item()
    return accuracy, macro_f1, class_accuracy.tolist()


def _interpretable_loss(model, min_distances, labels, cross_entropy, coefs,
                        hard_negative_map=None, hard_negative_margin=0.1,
                        hard_negative_weight_map=None, diversity_margin=0.7,
                        repulsion_margin=0.2, coverage_temperature=0.2,
                        coverage_floor=0.03):
    network = unwrap(model)
    identity = network.prototype_class_identity.to(labels.device)
    correct_mask = identity[:, labels].T.bool()
    wrong_mask = ~correct_mask

    correct_distances = min_distances.masked_fill(~correct_mask, float("inf"))
    wrong_distances = min_distances.masked_fill(~wrong_mask, float("inf"))
    cluster_cost = correct_distances.min(dim=1).values.mean()
    separation_cost = wrong_distances.min(dim=1).values.mean()

    basis = F.normalize(network.prototype_vectors.flatten(1), p=2, dim=1)
    basis = basis.view(network.num_classes, network.num_prototypes_per_class, -1)
    gram = basis @ basis.transpose(1, 2)
    eye = torch.eye(gram.shape[-1], device=gram.device).expand_as(gram)
    orth_cost = (gram - eye).square().sum()

    projection = basis.transpose(1, 2) @ basis
    subspace_separation = torch.pdist(projection.flatten(1), p=2).sum() / (2.0 ** 0.5)

    l1_mask = 1 - identity.T
    l1 = (network.last_layer.weight * l1_mask).abs().sum()
    diversity_cost = torch.zeros((), device=labels.device)
    repulsion_cost = torch.zeros((), device=labels.device)
    coverage_cost = torch.zeros((), device=labels.device)
    scale_balance_cost = torch.zeros((), device=labels.device)
    detail_supervision_cost = torch.zeros((), device=labels.device)
    gate_cost = torch.zeros((), device=labels.device)
    offset_cost = torch.zeros((), device=labels.device)
    if "div" in coefs or "repel" in coefs:
        flat_basis = basis.flatten(0, 1)
        gram_all = flat_basis @ flat_basis.T
        class_ids = identity.argmax(dim=1)
        same = class_ids[:, None].eq(class_ids[None, :])
        off_diag = ~torch.eye(gram_all.size(0), dtype=torch.bool, device=gram_all.device)
        same_pairs = same & off_diag
        diff_pairs = ~same
        diversity_cost = F.relu(gram_all[same_pairs] - diversity_margin).mean()
        repulsion_cost = F.relu(gram_all[diff_pairs] - repulsion_margin).mean()
    if coefs.get("coverage", 0.0) > 0:
        # Encourage each class's prototypes to receive comparable soft usage.
        per_sample = []
        for label in labels.unique():
            mask = labels == label
            class_proto = min_distances[mask][:, identity[:, label].bool()]
            assignment = F.softmax(-class_proto / coverage_temperature, dim=1).mean(dim=0)
            floor = min(coverage_floor, 1.0 / assignment.numel())
            per_sample.append(F.relu(floor - assignment).square().mean())
        if per_sample:
            coverage_cost = torch.stack(per_sample).mean()
    if coefs.get("scale_balance", 0.0) > 0 and getattr(network, "hierarchical_scale_logits", None) is not None:
        weights = F.softmax(network.hierarchical_scale_logits, dim=0)
        target = torch.tensor([0.2, 0.3, 0.5], device=weights.device, dtype=weights.dtype)
        scale_balance_cost = F.kl_div(weights.clamp_min(1e-8).log(), target, reduction="sum")
    if coefs.get("detail_sup", 0.0) > 0 and hasattr(network, "detail_gate_prediction"):
        detail_supervision_cost = F.mse_loss(network.detail_gate_prediction, network.detail_gate_target)
    if coefs.get("gate", 0.0) > 0 and getattr(network, "sg_gate", None) is not None:
        gate_cost = network.sg_gate.regularization()
    if coefs.get("offset", 0.0) > 0 and getattr(network, "deformable_head", None) is not None:
        offset_cost = network.deformable_head.regularization()
    hard_negative_cost = torch.zeros((), device=labels.device)
    if hard_negative_map is not None and "hard_neg" in coefs:
        valid_hard_negative = torch.tensor(
            [int(label) in hard_negative_map for label in labels.cpu()],
            device=labels.device,
            dtype=torch.bool,
        )
        hard_labels = torch.tensor(
            [hard_negative_map.get(int(label), int(label)) for label in labels.cpu()],
            device=labels.device,
        )
        hard_mask = identity[:, hard_labels].T.bool()
        true_min = min_distances.masked_fill(~correct_mask, float("inf")).min(dim=1).values
        hard_min = min_distances.masked_fill(~hard_mask, float("inf")).min(dim=1).values
        hard_cost = F.relu(hard_negative_margin + true_min - hard_min)
        if hard_negative_weight_map is not None:
            weights = torch.tensor(
                [hard_negative_weight_map.get(int(label), 1.0) for label in labels.cpu()],
                device=labels.device,
                dtype=hard_cost.dtype,
            )
            hard_cost = hard_cost * weights
        if valid_hard_negative.any():
            hard_negative_cost = hard_cost[valid_hard_negative].mean()
    total = (
        coefs["crs_ent"] * cross_entropy
        + coefs["clst"] * cluster_cost
        + coefs["sep"] * separation_cost
        + coefs["l1"] * l1
        + coefs["orth"] * orth_cost
        + coefs["sub_sep"] * subspace_separation
        + coefs.get("div", 0.0) * diversity_cost
        + coefs.get("repel", 0.0) * repulsion_cost
        + coefs.get("hard_neg", 0.0) * hard_negative_cost
        + coefs.get("coverage", 0.0) * coverage_cost
        + coefs.get("scale_balance", 0.0) * scale_balance_cost
        + coefs.get("detail_sup", 0.0) * detail_supervision_cost
        + coefs.get("gate", 0.0) * gate_cost
        + coefs.get("offset", 0.0) * offset_cost
    )
    return total


def run_epoch(
    model, loader, device, num_classes, optimizer=None, coefs=None, max_batches=None,
    hard_negative_map=None, hard_negative_margin=0.1, diversity_margin=0.7,
    repulsion_margin=0.2, hard_negative_weight_map=None, coverage_temperature=0.2,
    coverage_floor=0.03,
):
    training = optimizer is not None
    model.train(training)
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    total_examples = 0

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits, min_distances = model(images)
            cross_entropy = F.cross_entropy(logits, labels)
            loss = cross_entropy
            if training:
                loss = _interpretable_loss(
                    model, min_distances, labels, cross_entropy, coefs,
                    hard_negative_map=hard_negative_map,
                    hard_negative_margin=hard_negative_margin,
                    hard_negative_weight_map=hard_negative_weight_map,
                    coverage_temperature=coverage_temperature,
                    coverage_floor=coverage_floor,
                    diversity_margin=diversity_margin,
                    repulsion_margin=repulsion_margin,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                network = unwrap(model)
                with torch.no_grad():
                    network.prototype_vectors.copy_(
                        F.normalize(network.prototype_vectors, p=2, dim=1)
                    )

            predictions = logits.argmax(dim=1)
            flat = (labels * num_classes + predictions).detach().cpu()
            confusion += torch.bincount(
                flat, minlength=num_classes * num_classes
            ).view(num_classes, num_classes)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size
            if max_batches is not None and total_examples >= max_batches * loader.batch_size:
                break

    accuracy, macro_f1, per_class_accuracy = _classification_metrics(confusion)
    return EpochResult(
        loss=total_loss / total_examples,
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class_accuracy=per_class_accuracy,
        confusion_matrix=confusion.tolist(),
    )


def run_classifier_epoch(model, loader, device, num_classes, optimizer=None, max_batches=None):
    """Cross-entropy epoch for an ordinary classifier."""
    training = optimizer is not None
    model.train(training)
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    total_examples = 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            predictions = logits.argmax(dim=1)
            flat = (labels * num_classes + predictions).detach().cpu()
            confusion += torch.bincount(flat, minlength=num_classes * num_classes).view(num_classes, num_classes)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size
            if max_batches is not None and total_examples >= max_batches * loader.batch_size:
                break
    accuracy, macro_f1, per_class_accuracy = _classification_metrics(confusion)
    return EpochResult(total_loss / total_examples, accuracy, macro_f1,
                       per_class_accuracy, confusion.tolist())


def _protopnet_loss(model, min_distances, labels, cross_entropy, coefs):
    network = unwrap(model)
    identity = network.prototype_class_identity.to(labels.device)
    correct = identity[:, labels].T.bool()
    wrong = ~correct
    max_dist = float(network.prototype_shape[1] * network.prototype_shape[2] * network.prototype_shape[3])
    cluster = (min_distances.masked_fill(~correct, max_dist).min(dim=1).values).mean()
    separation = (min_distances.masked_fill(~wrong, max_dist).min(dim=1).values).mean()
    l1_mask = 1 - identity.T
    l1 = (network.last_layer.weight * l1_mask).abs().sum()
    return (coefs["crs_ent"] * cross_entropy + coefs["clst"] * cluster
            + coefs["sep"] * separation + coefs["l1"] * l1)


def run_prototype_epoch(model, loader, device, num_classes, optimizer=None,
                        coefs=None, max_batches=None):
    """Epoch for standard ProtoPNet (CE + cluster/separation/L1 losses)."""
    training = optimizer is not None
    model.train(training)
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    total_examples = 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits, min_distances = model(images)
            cross_entropy = F.cross_entropy(logits, labels)
            loss = cross_entropy
            if training:
                loss = _protopnet_loss(model, min_distances, labels, cross_entropy, coefs)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    network = unwrap(model)
                    network.prototype_vectors.copy_(F.normalize(network.prototype_vectors, p=2, dim=1))
            predictions = logits.argmax(dim=1)
            flat = (labels * num_classes + predictions).detach().cpu()
            confusion += torch.bincount(flat, minlength=num_classes * num_classes).view(num_classes, num_classes)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size
            if max_batches is not None and total_examples >= max_batches * loader.batch_size:
                break
    accuracy, macro_f1, per_class_accuracy = _classification_metrics(confusion)
    return EpochResult(total_loss / total_examples, accuracy, macro_f1,
                       per_class_accuracy, confusion.tolist())
