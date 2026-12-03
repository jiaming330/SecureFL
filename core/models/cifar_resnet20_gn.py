"""Candidate compact CIFAR residual baseline for the next experiment stage.

Three stages of three two-convolution residual blocks, widths 16/32/64.
Uses GroupNorm and learned projection shortcuts at downsampling boundaries.
Inspired by the standard CIFAR residual architecture (He et al., 2016):
https://arxiv.org/abs/1512.03385 . This adaptation is not a novel architecture,
nor an exact reproduction of the paper's BatchNorm training recipe.
Not used in the V15 100-round experiments; learning quality is unverified.
"""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.first = nn.Conv2d(incoming, outgoing, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, outgoing)
        self.second = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, outgoing)
        self.shortcut = nn.Identity() if stride == 1 and incoming == outgoing else nn.Sequential(
            nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False), nn.GroupNorm(8, outgoing))
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.relu(self.norm1(self.first(x)))
        return self.relu(self.norm2(self.second(x)) + residual)


class CifarResNet20GN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, 16), nn.ReLU(inplace=False))
        blocks = []
        incoming = 16
        for stage, outgoing in enumerate([16, 32, 64]):
            for block in range(3):
                stride = 2 if stage > 0 and block == 0 else 1
                blocks.append(ResidualBlock(incoming, outgoing, stride))
                incoming = outgoing
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.classifier(self.pool(self.blocks(self.stem(x))).flatten(1))


def verify():
    torch.set_num_threads(2)
    torch.manual_seed(47)
    model = CifarResNet20GN()
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    assert all(v.is_floating_point() for v in model.state_dict().values())
    x = torch.randn(2, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (2, 10)
    nn.CrossEntropyLoss()(logits, torch.tensor([2, 7])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    reference = {k: v.clone() for k, v in model.state_dict().items()}
    vector = torch.cat([v.flatten() for v in reference.values()])
    offset = 0
    restored = {}
    for key, value in reference.items():
        restored[key] = vector[offset:offset + value.numel()].reshape(value.shape).clone()
        offset += value.numel()
    clone = CifarResNet20GN()
    clone.load_state_dict(restored, strict=True)
    model.eval()
    clone.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x), clone(x), rtol=0, atol=0)
    count = sum(p.numel() for p in model.parameters())
    return {"passed": True, "parameter_count": count, "packs_at_4096": (count + 4095) // 4096,
            "small_cnn_parameter_count": 242122, "parameter_ratio_vs_small_cnn": count / 242122,
            "state_all_floating_point": True, "forward_backward_checked": True,
            "flatten_restore_exact": True, "learning_experiment_completed": False,
            "device_for_checks": "cpu"}


if __name__ == "__main__":
    from pathlib import Path
    import json
    result = verify()
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
