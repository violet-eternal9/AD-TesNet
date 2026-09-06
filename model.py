import torch
import torch.nn as nn
import torch.nn.functional as F

from models.resnet_features import resnet18_features, resnet34_features, resnet50_features, resnet101_features, resnet152_features
from models.densenet_features import densenet121_features, densenet161_features, densenet169_features, densenet201_features
from models.vgg_features import vgg11_features, vgg11_bn_features, vgg13_features, vgg13_bn_features, vgg16_features, vgg16_bn_features,\
                         vgg19_features, vgg19_bn_features

from util.receptive_field import compute_proto_layer_rf_info_v2

base_architecture_to_features = {'resnet18': resnet18_features,
                                 'resnet34': resnet34_features,
                                 'resnet50': resnet50_features,
                                 'resnet101': resnet101_features,
                                 'resnet152': resnet152_features,
                                 'densenet121': densenet121_features,
                                 'densenet161': densenet161_features,
                                 'densenet169': densenet169_features,
                                 'densenet201': densenet201_features,
                                 'vgg11': vgg11_features,
                                 'vgg11_bn': vgg11_bn_features,
                                 'vgg13': vgg13_features,
                                 'vgg13_bn': vgg13_bn_features,
                                 'vgg16': vgg16_features,
                                 'vgg16_bn': vgg16_bn_features,
                                 'vgg19': vgg19_features,
                                 'vgg19_bn': vgg19_bn_features}


class MultiScalePrototypeAttention(nn.Module):
    """Lightweight scale-aware attention before the transparent prototype space."""
    def __init__(self, channels):
        super().__init__()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.context = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.mix = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        hidden = max(channels // 8, 8)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1), nn.Sigmoid(),
        )
        # Start as an exact identity so pretrained TesNet features are not
        # disrupted at initialization; the residual branch is learned later.
        nn.init.zeros_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(self, x):
        multi = self.mix(torch.cat((self.local(x), self.context(x)), dim=1))
        spatial = torch.sigmoid(multi.mean(dim=1, keepdim=True))
        gate = self.channel_gate(multi)
        return x + self.norm(multi) * spatial * gate


class MultiScaleAuxiliaryHead(nn.Module):
    """Global multi-scale context head kept separate from prototype features."""
    def __init__(self, channels, num_classes):
        super().__init__()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.context = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.mix = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, max(channels // 8, 8), 1),
                                  nn.ReLU(inplace=True), nn.Conv2d(max(channels // 8, 8), channels, 1), nn.Sigmoid())
        self.classifier = nn.Linear(channels, num_classes)
        self.fusion_logit = nn.Parameter(torch.tensor(-4.0))

    def forward(self, x):
        features = self.mix(torch.cat((self.local(x), self.context(x)), dim=1))
        features = features * self.gate(features) + x
        return self.classifier(F.adaptive_avg_pool2d(features, 1).flatten(1))

class TESNet(nn.Module):
    def __init__(self, features, img_size, prototype_shape,
                 proto_layer_rf_info, num_classes, init_weights=True,
                 prototype_activation_function='log',
                 add_on_layers_type='bottleneck',
                 use_multiscale_attention=False,
                 use_auxiliary_attention=False,
                 use_prototype_conditioned_attention=False,
                 use_hierarchical_prototypes=False,
                 hierarchical_scale='all',
                 use_detail_guided_prototypes=False,
                 detail_gate_mode='both',
                 use_prototype_conditioned_detail=False):

        super(TESNet, self).__init__()
        self.img_size = img_size
        self.prototype_shape = prototype_shape
        self.num_prototypes = prototype_shape[0]
        self.num_classes = num_classes
        self.epsilon = 1e-4

        self.prototype_activation_function = prototype_activation_function #log

        assert(self.num_prototypes % self.num_classes == 0)
        # a onehot indication matrix for each prototype's class identity
        self.prototype_class_identity = torch.zeros(self.num_prototypes,
                                                    self.num_classes)

        self.num_prototypes_per_class = self.num_prototypes // self.num_classes
        for j in range(self.num_prototypes):
            self.prototype_class_identity[j, j // self.num_prototypes_per_class] = 1

        self.proto_layer_rf_info = proto_layer_rf_info

        self.features = features #

        features_name = str(self.features).upper()
        if features_name.startswith('VGG') or features_name.startswith('RES'):
            first_add_on_layer_in_channels = \
                [i for i in features.modules() if isinstance(i, nn.Conv2d)][-1].out_channels
        elif features_name.startswith('DENSE'):
            first_add_on_layer_in_channels = \
                [i for i in features.modules() if isinstance(i, nn.BatchNorm2d)][-1].num_features
        else:
            raise Exception('other base base_architecture NOT implemented')

        if add_on_layers_type == 'bottleneck':
            add_on_layers = []
            current_in_channels = first_add_on_layer_in_channels
            while (current_in_channels > self.prototype_shape[1]) or (len(add_on_layers) == 0):
                current_out_channels = max(self.prototype_shape[1], (current_in_channels // 2))
                add_on_layers.append(nn.Conv2d(in_channels=current_in_channels,
                                               out_channels=current_out_channels,
                                               kernel_size=1))
                add_on_layers.append(nn.ReLU())
                add_on_layers.append(nn.Conv2d(in_channels=current_out_channels,
                                               out_channels=current_out_channels,
                                               kernel_size=1))
                if current_out_channels > self.prototype_shape[1]:
                    add_on_layers.append(nn.ReLU())
                else:
                    assert(current_out_channels == self.prototype_shape[1])
                    add_on_layers.append(nn.Sigmoid())
                current_in_channels = current_in_channels // 2
            self.add_on_layers = nn.Sequential(*add_on_layers)
        else:
            self.add_on_layers = nn.Sequential(
                nn.Conv2d(in_channels=first_add_on_layer_in_channels, out_channels=self.prototype_shape[1], kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=self.prototype_shape[1], out_channels=self.prototype_shape[1], kernel_size=1),
                nn.Sigmoid()
                )
        self.use_multiscale_attention = use_multiscale_attention
        self.use_auxiliary_attention = use_auxiliary_attention
        self.use_prototype_conditioned_attention = use_prototype_conditioned_attention
        self.use_hierarchical_prototypes = use_hierarchical_prototypes
        self.hierarchical_scale = hierarchical_scale
        self.use_detail_guided_prototypes = use_detail_guided_prototypes
        if detail_gate_mode not in ('both', 'layer2', 'layer3'):
            raise ValueError(f'Unsupported detail_gate_mode: {detail_gate_mode}')
        self.detail_gate_mode = detail_gate_mode
        self.use_prototype_conditioned_detail = use_prototype_conditioned_detail
        self.prototype_detail_scale = nn.Parameter(torch.tensor(0.0))
        self.hierarchical_warmup = False
        self.multiscale_attention = (
            MultiScalePrototypeAttention(self.prototype_shape[1])
            if use_multiscale_attention else nn.Identity()
        )
        self.auxiliary_attention = (
            MultiScaleAuxiliaryHead(first_add_on_layer_in_channels, num_classes)
            if use_auxiliary_attention else None
        )
        self.prototype_attention_scale = nn.Parameter(torch.tensor(0.0))
        if use_detail_guided_prototypes:
            self.detail_gate2 = nn.Conv2d(128, 1, 1)
            self.detail_gate3 = nn.Conv2d(256, 1, 1)
            self.detail_gate_scale = nn.Parameter(torch.tensor(0.0))
            nn.init.zeros_(self.detail_gate2.weight); nn.init.zeros_(self.detail_gate2.bias)
            nn.init.zeros_(self.detail_gate3.weight); nn.init.zeros_(self.detail_gate3.bias)
        if use_hierarchical_prototypes:
            if not str(self.features).upper().startswith('RES'):
                raise ValueError('hierarchical prototypes currently require a ResNet backbone')
            channels = self.prototype_shape[1]
            self.hierarchical_projections = nn.ModuleList([
                nn.Sequential(nn.Conv2d(128, channels, 1), nn.Sigmoid()),
                nn.Sequential(nn.Conv2d(256, channels, 1), nn.Sigmoid()),
            ])
            self.hierarchical_prototypes = nn.ParameterList([
                nn.Parameter(torch.rand(self.prototype_shape)),
                nn.Parameter(torch.rand(self.prototype_shape)),
            ])
            self.hierarchical_classifiers = nn.ModuleList([
                nn.Linear(self.num_prototypes, self.num_classes, bias=False),
                nn.Linear(self.num_prototypes, self.num_classes, bias=False),
            ])
            self.hierarchical_scale_logits = nn.Parameter(torch.tensor([-2.0, -2.0, 2.0]))
            self._initialize_hierarchical_classifiers()
        else:
            self.hierarchical_projections = nn.ModuleList()
            self.hierarchical_prototypes = nn.ParameterList()
            self.hierarchical_classifiers = nn.ModuleList()
            self.hierarchical_scale_logits = None
        
        self.prototype_vectors = nn.Parameter(torch.rand(self.prototype_shape),
                                              requires_grad=True)

        self.ones = nn.Parameter(torch.ones(self.prototype_shape),
                                 requires_grad=False)

        self.last_layer = nn.Linear(self.num_prototypes, self.num_classes,
                                    bias=False)

        if init_weights:
            self._initialize_weights()

    def conv_features(self, x):

        x = self.features(x)
        x = self.add_on_layers(x)
        x = self.multiscale_attention(x)
        if self.use_prototype_conditioned_attention:
            x = self.prototype_conditioned_features(x)

        return x

    def prototype_conditioned_features(self, x):
        """Use prototype similarity as a spatial gate while preserving identity at init."""
        normalized_x = F.normalize(x, p=2, dim=1)
        normalized_p = F.normalize(self.prototype_vectors, p=2, dim=1)
        evidence = F.conv2d(normalized_x, normalized_p).amax(dim=1, keepdim=True)
        evidence = (evidence - evidence.mean(dim=(2, 3), keepdim=True)) / evidence.std(
            dim=(2, 3), keepdim=True).clamp_min(1e-4)
        evidence = torch.sigmoid(evidence)
        strength = 0.25 * torch.tanh(self.prototype_attention_scale)
        return x * (1.0 + strength * evidence)

    def prototype_conditioned_detail_features(self, x):
        """Gate locations supported by multiple prototype evidences."""
        normalized_x = F.normalize(x, p=2, dim=1)
        normalized_p = F.normalize(self.prototype_vectors, p=2, dim=1)
        evidence = F.conv2d(normalized_x, normalized_p)
        k = min(8, evidence.shape[1])
        evidence = evidence.topk(k, dim=1).values.mean(dim=1, keepdim=True)
        evidence = (evidence - evidence.mean(dim=(2, 3), keepdim=True)) / evidence.std(
            dim=(2, 3), keepdim=True).clamp_min(1e-4)
        gate = torch.sigmoid(evidence)
        strength = 0.35 * torch.tanh(self.prototype_detail_scale)
        self.prototype_detail_prediction = gate
        return x * (1.0 + strength * gate)

    def hierarchical_backbone_features(self, x):
        features = self.features
        x = features.maxpool(features.relu(features.bn1(features.conv1(x))))
        x = features.layer1(x)
        layer2 = features.layer2(x)
        layer3 = features.layer3(layer2)
        layer4 = features.layer4(layer3)
        return layer2, layer3, layer4

    def detail_guided_layer4(self, layer2, layer3, layer4):
        gate2 = F.interpolate(self.detail_gate2(layer2), size=layer4.shape[-2:], mode='bilinear', align_corners=False)
        gate3 = F.interpolate(self.detail_gate3(layer3), size=layer4.shape[-2:], mode='bilinear', align_corners=False)
        if self.detail_gate_mode == 'layer2':
            gate3 = torch.zeros_like(gate2)
        elif self.detail_gate_mode == 'layer3':
            gate2 = torch.zeros_like(gate3)
        gate = torch.sigmoid(gate2 + gate3)
        target = torch.sigmoid(layer4.detach().mean(dim=1, keepdim=True))
        self.detail_gate_prediction = gate
        self.detail_gate_target = F.interpolate(target, size=gate.shape[-2:], mode='bilinear', align_corners=False)
        strength = 0.5 * torch.tanh(self.detail_gate_scale)
        return layer4 * (1.0 + strength * gate)

    def _initialize_hierarchical_classifiers(self):
        with torch.no_grad():
            for classifier in self.hierarchical_classifiers:
                classifier.weight.fill_(-0.5)
                for pid in range(self.num_prototypes):
                    cls = self.prototype_class_identity[pid].argmax()
                    classifier.weight[cls, pid] = 1.0

    @staticmethod
    def prototype_logits(features, prototypes, classifier):
        features = F.normalize(features, p=2, dim=1)
        prototypes = F.normalize(prototypes, p=2, dim=1)
        activations = F.conv2d(features, prototypes).amax(dim=(2, 3))
        return classifier(activations)

    def _cosine_convolution(self, x):

        x = F.normalize(x,p=2,dim=1)
        now_prototype_vectors = F.normalize(self.prototype_vectors,p=2,dim=1)
        distances = F.conv2d(input=x, weight=now_prototype_vectors)
        distances = -distances

        return distances
    def _project2basis(self,x):

        now_prototype_vectors = F.normalize(self.prototype_vectors, p=2, dim=1)
        distances = F.conv2d(input=x, weight=now_prototype_vectors)
        return distances

    def prototype_distances(self, x):

        conv_features = self.conv_features(x)
        cosine_distances = self._cosine_convolution(conv_features)
        project_distances = self._project2basis(conv_features)

        return project_distances,cosine_distances

    def distance_2_similarity(self, distances):

        if self.prototype_activation_function == 'log':
            return torch.log((distances + 1) / (distances + self.epsilon))
        elif self.prototype_activation_function == 'linear':
            return -distances
        else:
            raise Exception('other activation function NOT implemented')

    def global_min_pooling(self,distances):

        min_distances = -F.max_pool2d(-distances,
                                      kernel_size=(distances.size()[2],
                                                   distances.size()[3]))
        min_distances = min_distances.view(-1, self.num_prototypes)

        return min_distances

    def global_max_pooling(self,distances):

        max_distances = F.max_pool2d(distances,
                                      kernel_size=(distances.size()[2],
                                                   distances.size()[3]))
        max_distances = max_distances.view(-1, self.num_prototypes)

        return max_distances

    def forward(self, x):
        if self.use_hierarchical_prototypes or self.use_detail_guided_prototypes:
            layer2, layer3, backbone_features = self.hierarchical_backbone_features(x)
        else:
            layer2 = layer3 = None
            backbone_features = self.features(x)
        if self.auxiliary_attention is not None:
            auxiliary_logits = self.auxiliary_attention(backbone_features)
        else:
            auxiliary_logits = None
        if self.use_detail_guided_prototypes:
            backbone_features = self.detail_guided_layer4(layer2, layer3, backbone_features)
        x = self.add_on_layers(backbone_features)
        x = self.multiscale_attention(x)
        if self.use_prototype_conditioned_detail:
            x = self.prototype_conditioned_detail_features(x)
        if self.use_prototype_conditioned_attention:
            x = self.prototype_conditioned_features(x)
        project_distances = self._project2basis(x)
        cosine_distances = self._cosine_convolution(x)
        cosine_min_distances = self.global_min_pooling(cosine_distances)

        project_max_distances = self.global_max_pooling(project_distances)
        prototype_activations = project_max_distances
        logits = self.last_layer(prototype_activations)
        if self.use_hierarchical_prototypes:
            scale_logits = [
                self.prototype_logits(self.hierarchical_projections[0](layer2), self.hierarchical_prototypes[0], self.hierarchical_classifiers[0]),
                self.prototype_logits(self.hierarchical_projections[1](layer3), self.hierarchical_prototypes[1], self.hierarchical_classifiers[1]),
                logits,
            ]
            if self.hierarchical_scale == 'layer2':
                logits = scale_logits[0]
                return logits, cosine_min_distances
            if self.hierarchical_scale == 'layer3':
                logits = scale_logits[1]
                return logits, cosine_min_distances
            if self.hierarchical_scale == 'layer4':
                return logits, cosine_min_distances
            if self.hierarchical_warmup:
                weights = torch.tensor([0.45, 0.45, 0.10], device=logits.device, dtype=logits.dtype)
            else:
                weights = F.softmax(self.hierarchical_scale_logits, dim=0)
            logits = sum(weight * value for weight, value in zip(weights, scale_logits))
        if auxiliary_logits is not None:
            fusion = torch.sigmoid(self.auxiliary_attention.fusion_logit)
            logits = logits + fusion * auxiliary_logits
        return logits, cosine_min_distances

    def push_forward(self, x):

        conv_output = self.conv_features(x) #[batchsize,128,14,14]

        distances = self._project2basis(conv_output)
        distances = - distances
        return conv_output, distances

    def set_last_layer_incorrect_connection(self, incorrect_strength):

        positive_one_weights_locations = torch.t(self.prototype_class_identity)
        negative_one_weights_locations = 1 - positive_one_weights_locations

        correct_class_connection = 1
        incorrect_class_connection = incorrect_strength
        self.last_layer.weight.data.copy_(
            correct_class_connection * positive_one_weights_locations
            + incorrect_class_connection * negative_one_weights_locations)

    def _initialize_weights(self):
        for m in self.add_on_layers.modules():
            if isinstance(m, nn.Conv2d):
                # every init technique has an underscore _ in the name
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.set_last_layer_incorrect_connection(incorrect_strength=-0.5)



def construct_TesNet(base_architecture, pretrained=True, img_size=224,
                    prototype_shape=(2000, 128, 1, 1), num_classes=51,
                    prototype_activation_function='log',
                    add_on_layers_type='bottleneck',
                    use_multiscale_attention=False,
                    use_auxiliary_attention=False,
                    use_prototype_conditioned_attention=False,
                    use_hierarchical_prototypes=False,
                    hierarchical_scale='all',
                    use_detail_guided_prototypes=False,
                    detail_gate_mode='both',
                    use_prototype_conditioned_detail=False):
    features = base_architecture_to_features[base_architecture](pretrained=pretrained)
    layer_filter_sizes, layer_strides, layer_paddings = features.conv_info()
    proto_layer_rf_info = compute_proto_layer_rf_info_v2(img_size=img_size,#224
                                                         layer_filter_sizes=layer_filter_sizes,#
                                                         layer_strides=layer_strides,
                                                         layer_paddings=layer_paddings,
                                                         prototype_kernel_size=prototype_shape[2])
    return TESNet(features=features,
                 img_size=img_size,
                 prototype_shape=prototype_shape,
                 proto_layer_rf_info=proto_layer_rf_info,
                 num_classes=num_classes,
                 init_weights=True,
                 prototype_activation_function=prototype_activation_function,
                 add_on_layers_type=add_on_layers_type,
                 use_multiscale_attention=use_multiscale_attention,
                 use_auxiliary_attention=use_auxiliary_attention,
                 use_prototype_conditioned_attention=use_prototype_conditioned_attention,
                 use_hierarchical_prototypes=use_hierarchical_prototypes,
                 hierarchical_scale=hierarchical_scale,
                 use_detail_guided_prototypes=use_detail_guided_prototypes,
                 detail_gate_mode=detail_gate_mode,
                 use_prototype_conditioned_detail=use_prototype_conditioned_detail)
