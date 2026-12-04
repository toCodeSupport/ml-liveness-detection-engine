"""Neural network model encoder definitions for Anti-Spoofing."""

import logging
import re
from typing import Any

import torch
from torch import nn

from app.core.nn.backbones.densenet import DenseNet
from app.core.nn.backbones.mobilenet import MobileNet
from app.core.nn.backbones.resnet import BasicBlock, Bottleneck, ResNet
from app.core.nn.backbones.senet import (
    SENet,
    SEResNeXtBottleneck,
)

logger = logging.getLogger(__name__)


def _load_url_safely(url: str) -> dict[str, Any] | None:
    try:
        return torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=False)
    except (OSError, RuntimeError) as e:
        logger.warning(f"Could not download pretrained weights from {url}: {e}")
        return None


def mobilenet(device: str | torch.device = "cpu", *argv: Any, **kwargs: Any) -> nn.Module:
    model = MobileNet(*argv, **kwargs)
    return model.to(device)


def resnet18(
    device: str | torch.device = "cpu", out_features: int = 1, pretrained: bool = False, *argv: Any, **kwargs: Any
) -> nn.Module:
    model = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
    if pretrained:
        sd = _load_url_safely("https://download.pytorch.org/models/resnet18-5c106cde.pth")
        if sd:
            model.load_state_dict(sd)

    model.fc = nn.Linear(model.fc.in_features, out_features)
    return model.to(device)


def resnet34(
    device: str | torch.device = "cpu", out_features: int = 1, pretrained: bool = False, *argv: Any, **kwargs: Any
) -> nn.Module:
    model = ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
    if pretrained:
        sd = _load_url_safely("https://download.pytorch.org/models/resnet34-333f7ec4.pth")
        if sd:
            model.load_state_dict(sd)

    model.fc = nn.Linear(model.fc.in_features, out_features)
    return model.to(device)


def resnet50(
    device: str | torch.device = "cpu", out_features: int = 1, pretrained: bool = False, *argv: Any, **kwargs: Any
) -> nn.Module:
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        sd = _load_url_safely("https://download.pytorch.org/models/resnet50-19c8e357.pth")
        if sd:
            model.load_state_dict(sd)

    model.fc = nn.Linear(model.fc.in_features, out_features)
    return model.to(device)


def se_resnext50(
    device: str | torch.device = "cpu", out_features: int = 1, pretrained: bool = False, *argv: Any, **kwargs: Any
) -> nn.Module:
    model = SENet(
        SEResNeXtBottleneck,
        [3, 4, 6, 3],
        groups=32,
        reduction=16,
        inplanes=64,
        input_3x3=False,
        downsample_kernel_size=1,
        downsample_padding=0,
        **kwargs,
    )
    if pretrained:
        sd = _load_url_safely("http://data.lip6.fr/cadene/pretrainedmodels/se_resnext50_32x4d-a260b3a4.pth")
        if sd:
            model.load_state_dict(sd)

    model.last_linear = nn.Linear(model.last_linear.in_features, out_features)
    return model.to(device)


def densenet121(
    device: str | torch.device = "cpu", out_features: int = 1, pretrained: bool = False, *argv: Any, **kwargs: Any
) -> nn.Module:
    model = DenseNet(32, (6, 12, 24, 16), 64, **kwargs)
    if pretrained:
        _load_densenet(model, "https://download.pytorch.org/models/densenet121-a639ec97.pth")

    model.classifier = nn.Linear(model.classifier.in_features, out_features)
    return model.to(device)


def _load_densenet(model: DenseNet, model_url: str) -> None:
    pattern = re.compile(
        r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$"
    )

    state_dict = _load_url_safely(model_url)
    if not state_dict:
        return
    for key in list(state_dict.keys()):
        res = pattern.match(key)
        if res:
            new_key = res.group(1) + res.group(2)
            state_dict[new_key] = state_dict[key]
            del state_dict[key]
    model.load_state_dict(state_dict)
