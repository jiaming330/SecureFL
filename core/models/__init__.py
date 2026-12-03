from .mlp import MLP
from .cifar_cnn import CIFARSmallCNN
from .cnn import SmallCNN


def build_model(name: str, num_classes: int = 10):
    key = name.upper().replace("-", "_")
    if key == "MLP":
        return MLP(num_classes=num_classes)
    if key in {"CIFAR_SMALL_CNN", "CIFARSMALLCNN", "SMALL_CNN"}:
        return CIFARSmallCNN(num_classes=num_classes)
    if key in {"CNN", "CNN_GRAY", "FASHION_CNN"}:
        return SmallCNN(in_channels=1, num_classes=num_classes)
    if key in {"CIFAR_CNN", "CNN_CIFAR10", "CIFAR10_CNN"}:
        return SmallCNN(in_channels=3, num_classes=num_classes)
    if key == "CIFAR_RESNET18_GN":
        from .cifar_resnet import cifar_resnet18_gn
        return cifar_resnet18_gn(num_classes=num_classes)
    if key in {"CIFAR_RESNET20_GN", "RESNET20_GN"}:
        from .cifar_resnet20_gn import CifarResNet20GN
        return CifarResNet20GN(num_classes=num_classes)
    raise ValueError(f"Unsupported model: {name}")
