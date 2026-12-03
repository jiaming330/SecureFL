"""Standard stronger CIFAR baseline; architecture is not a research contribution."""
from torch import nn
from torchvision.models import resnet18


def cifar_resnet18_gn(num_classes=10):
    # GroupNorm avoids aggregating BatchNorm running statistics/counters.
    model = resnet18(weights=None, num_classes=num_classes,
                     norm_layer=lambda channels: nn.GroupNorm(32, channels))
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
