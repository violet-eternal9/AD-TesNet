"""Ordinary ResNet-34 and standard ProtoPNet models for RSI-CB256."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.resnet_features import resnet34_features
from util.receptive_field import compute_proto_layer_rf_info_v2


class ResNet34Baseline(nn.Module):
    """ImageNet-initialized ResNet-34 followed by global average pooling."""

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.features = resnet34_features(pretrained=pretrained)
        self.classifier = nn.Linear(512, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.classifier(x)


class ProtoPNet(nn.Module):
    """The standard squared-Euclidean ProtoPNet formulation.

    The prototype vectors are class-specific and logits are weighted sums of
    prototype similarities.  ``push_forward`` matches the legacy push utility
    used by this repository, so prototype visual evidence can be exported.
    """

    def __init__(
        self,
        num_classes,
        prototype_shape,
        img_size=224,
        pretrained=True,
        prototype_activation_function="log",
        add_on_layers_type="regular",
    ):
        super().__init__()
        self.img_size = img_size
        self.prototype_shape = tuple(prototype_shape)
        self.num_prototypes = self.prototype_shape[0]
        self.num_classes = num_classes
        self.num_prototypes_per_class = self.num_prototypes // num_classes
        self.epsilon = 1e-4
        self.prototype_activation_function = prototype_activation_function
        if self.num_prototypes % num_classes:
            raise ValueError("prototype count must be divisible by num_classes")

        identity = torch.zeros(self.num_prototypes, num_classes)
        for index in range(self.num_prototypes):
            identity[index, index // self.num_prototypes_per_class] = 1
        self.register_buffer("prototype_class_identity", identity)

        self.features = resnet34_features(pretrained=pretrained)
        in_channels = 512
        if add_on_layers_type == "bottleneck":
            self.add_on_layers = nn.Sequential(
                nn.Conv2d(in_channels, 256, 1), nn.ReLU(),
                nn.Conv2d(256, self.prototype_shape[1], 1), nn.Sigmoid(),
            )
        else:
            self.add_on_layers = nn.Sequential(
                nn.Conv2d(in_channels, self.prototype_shape[1], 1),
                nn.ReLU(),
                nn.Conv2d(self.prototype_shape[1], self.prototype_shape[1], 1),
                nn.Sigmoid(),
            )
        self.prototype_vectors = nn.Parameter(torch.rand(self.prototype_shape))
        self.register_buffer("ones", torch.ones(self.prototype_shape))
        self.last_layer = nn.Linear(self.num_prototypes, num_classes, bias=False)

        layer_filters, layer_strides, layer_paddings = self.features.conv_info()
        self.proto_layer_rf_info = compute_proto_layer_rf_info_v2(
            img_size, layer_filters, layer_strides, layer_paddings,
            self.prototype_shape[2],
        )
        self._initialize_weights()

    def conv_features(self, x):
        return self.add_on_layers(self.features(x))

    def prototype_distances(self, x):
        features = self.conv_features(x)
        prototypes = self.prototype_vectors
        ones = self.ones
        x2 = F.conv2d(features.square(), ones)
        xp = F.conv2d(features, prototypes)
        p2 = prototypes.square().sum(dim=(1, 2, 3)).view(1, -1, 1, 1)
        distances = (x2 - 2 * xp + p2).clamp_min(0)
        return features, distances

    def distance_2_similarity(self, distances):
        if self.prototype_activation_function == "log":
            return torch.log((distances + 1) / (distances + self.epsilon))
        if self.prototype_activation_function == "linear":
            return -distances
        raise ValueError(f"Unknown activation: {self.prototype_activation_function}")

    def forward(self, x):
        _, distances = self.prototype_distances(x)
        min_distances = -F.max_pool2d(
            -distances, kernel_size=distances.shape[-2:]
        ).flatten(1)
        logits = self.last_layer(self.distance_2_similarity(min_distances))
        return logits, min_distances

    def push_forward(self, x):
        features, distances = self.prototype_distances(x)
        # The legacy push utility searches for the minimum value, so expose
        # positive squared distances here (unlike the TesNet cosine path).
        return features, distances

    def set_last_layer_incorrect_connection(self, incorrect_strength=-0.5):
        positive = self.prototype_class_identity.T
        self.last_layer.weight.data.copy_(positive + incorrect_strength * (1 - positive))

    def _initialize_weights(self):
        for module in self.add_on_layers.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.set_last_layer_incorrect_connection()


def construct_protopnet(num_classes, prototype_shape, img_size=224, pretrained=True,
                        prototype_activation_function="log", add_on_layers_type="regular"):
    return ProtoPNet(
        num_classes=num_classes,
        prototype_shape=prototype_shape,
        img_size=img_size,
        pretrained=pretrained,
        prototype_activation_function=prototype_activation_function,
        add_on_layers_type=add_on_layers_type,
    )
