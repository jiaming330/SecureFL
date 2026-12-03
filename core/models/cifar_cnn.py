from torch import nn


class CIFARSmallCNN(nn.Module):
    """Compact convolutional network for controlled CIFAR-10 FL experiments.

    The model intentionally stays close to the existing MLP parameter budget
    (~242k trainable parameters) so that the number of CKKS packs at pack_size
    4096 remains comparable to the MNIST experiments while the learning task is
    substantially harder and convolutional.

    No BatchNorm or Dropout is used: this keeps the state dict purely floating
    point and avoids introducing extra stochastic/stateful effects into the
    CKKS precision comparison.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)
