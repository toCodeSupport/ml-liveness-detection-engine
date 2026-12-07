"""The two encoders the liveness ensemble uses (from legacy LIVENESS_DETECTION/models/encoders.py).

Only the architectures with trained weights are kept. ImageNet pretraining is never downloaded:
the trained checkpoints overwrite every weight anyway.
"""

from torch import nn

from app.liveness.backbones.densenet import DenseNet
from app.liveness.backbones.senet import SENet, SEResNeXtBottleneck


def densenet121(out_features: int = 1) -> nn.Module:
    model = DenseNet(32, (6, 12, 24, 16), 64)
    model.classifier = nn.Linear(model.classifier.in_features, out_features)
    return model


def se_resnext50(out_features: int = 1) -> nn.Module:
    model = SENet(
        SEResNeXtBottleneck,
        [3, 4, 6, 3],
        groups=32,
        reduction=16,
        inplanes=64,
        input_3x3=False,
        downsample_kernel_size=1,
        downsample_padding=0,
    )
    model.last_linear = nn.Linear(model.last_linear.in_features, out_features)
    return model


ENCODERS = {"densenet121": densenet121, "se_resnext50": se_resnext50}
