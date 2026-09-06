"""Adaptive and deformable transparent prototype network."""

import torch

import model as legacy_model
from util.receptive_field import compute_proto_layer_rf_info_v2
from models.deformable_prototype import DeformablePrototypeMatchingHead
from models.sg_gate import SemanticGuidedGate


class AD_TesNet(legacy_model.TESNet):
    """TesNet with a semantic-guided gate and deformable concept matching."""

    def __init__(
        self,
        *args,
        gate_gamma=0.5,
        deformable_points=4,
        max_offset=2.0,
        base_offset_radius=0.75,
        min_offset_spread=0.50,
        gate_temperature=0.5,
        gate_min_spatial_std=0.08,
        prototype_chunk_size=32,
        use_adaptive_gate=True,
        use_deformable_prototypes=True,
        **kwargs,
    ):
        kwargs.update(
            use_detail_guided_prototypes=False,
            use_hierarchical_prototypes=False,
            use_prototype_conditioned_detail=False,
        )
        super().__init__(*args, **kwargs)
        if not str(self.features).upper().startswith("RES"):
            raise ValueError("AD-TesNet currently supports ResNet backbones only")
        conv_channels = [m.out_channels for m in self.features.modules() if isinstance(m, torch.nn.Conv2d)]
        semantic_channels = conv_channels[-1]
        detail_channels = self.features.layer3[-1].conv2.out_channels
        self.sg_gate = SemanticGuidedGate(
            detail_channels=detail_channels,
            semantic_channels=semantic_channels,
            gamma=gate_gamma,
            spatial_temperature=gate_temperature,
            min_spatial_std=gate_min_spatial_std,
        ) if use_adaptive_gate else None
        self.deformable_head = DeformablePrototypeMatchingHead(
            channels=self.prototype_shape[1],
            num_prototypes=self.num_prototypes,
            num_points=deformable_points,
            max_offset=max_offset,
            base_offset_radius=base_offset_radius,
            min_offset_spread=min_offset_spread,
            prototype_chunk_size=prototype_chunk_size,
        ) if use_deformable_prototypes else None
        self.use_adaptive_gate = use_adaptive_gate
        self.use_deformable_prototypes = use_deformable_prototypes

    def _adaptive_embedding(self, x):
        _, layer3, layer4 = self.hierarchical_backbone_features(x)
        if self.sg_gate is not None:
            layer4 = self.sg_gate(layer3, layer4)
        embedded = self.add_on_layers(layer4)
        return self.multiscale_attention(embedded)

    def conv_features(self, x):
        return self._adaptive_embedding(x)

    def forward(self, x):
        embedded = self._adaptive_embedding(x)
        if self.deformable_head is not None:
            evidence = self.deformable_head(embedded, self.prototype_vectors)
        else:
            evidence = self._project2basis(embedded)
            self._last_fixed_evidence = evidence
        min_distances = (-evidence).amin(dim=(2, 3))
        activations = evidence.amax(dim=(2, 3))
        logits = self.last_layer(activations)
        return logits, min_distances

    def prototype_distances(self, x):
        embedded = self._adaptive_embedding(x)
        if self.deformable_head is not None:
            evidence = self.deformable_head(embedded, self.prototype_vectors)
        else:
            evidence = self._project2basis(embedded)
            self._last_fixed_evidence = evidence
        return evidence, -evidence

    def push_forward(self, x):
        # Push to a real, unwarped grid patch so each learned concept remains
        # traceable to one training patch. Deformation is learned around it.
        embedded = self._adaptive_embedding(x)
        fixed_similarity = self._project2basis(embedded)
        return embedded, -fixed_similarity

    def explanation_maps(self):
        maps = {}
        if self.sg_gate is not None:
            maps.update(self.sg_gate.evidence())
        if self.deformable_head is not None:
            maps.update(self.deformable_head.evidence())
        else:
            maps["prototype_evidence"] = self._last_fixed_evidence
        return maps


def construct_ad_tesnet(
    base_architecture="resnet34",
    pretrained=True,
    img_size=224,
    prototype_shape=(450, 64, 1, 1),
    num_classes=45,
    prototype_activation_function="log",
    add_on_layers_type="regular",
    gate_gamma=0.5,
    deformable_points=4,
    max_offset=2.0,
    base_offset_radius=0.75,
    min_offset_spread=0.50,
    gate_temperature=0.5,
    gate_min_spatial_std=0.08,
    prototype_chunk_size=32,
    use_adaptive_gate=True,
    use_deformable_prototypes=True,
):
    if base_architecture != "resnet34":
        raise ValueError("the current AD-TesNet configuration is validated for ResNet-34")
    features = legacy_model.base_architecture_to_features[base_architecture](pretrained=pretrained)
    filters, strides, paddings = features.conv_info()
    rf_info = compute_proto_layer_rf_info_v2(
        img_size=img_size,
        layer_filter_sizes=filters,
        layer_strides=strides,
        layer_paddings=paddings,
        prototype_kernel_size=prototype_shape[2],
    )
    return AD_TesNet(
        features=features,
        img_size=img_size,
        prototype_shape=prototype_shape,
        proto_layer_rf_info=rf_info,
        num_classes=num_classes,
        init_weights=True,
        prototype_activation_function=prototype_activation_function,
        add_on_layers_type=add_on_layers_type,
        gate_gamma=gate_gamma,
        deformable_points=deformable_points,
        max_offset=max_offset,
        base_offset_radius=base_offset_radius,
        min_offset_spread=min_offset_spread,
        gate_temperature=gate_temperature,
        gate_min_spatial_std=gate_min_spatial_std,
        prototype_chunk_size=prototype_chunk_size,
        use_adaptive_gate=use_adaptive_gate,
        use_deformable_prototypes=use_deformable_prototypes,
    )
