from typing import Dict
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate(model, dataset, batch_size: int, device: str, per_class: bool = False) -> Dict:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    class_counts, class_correct = None, None
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
        if per_class:
            if class_counts is None:
                class_counts = torch.zeros(logits.shape[1], dtype=torch.long)
                class_correct = torch.zeros_like(class_counts)
            labels = y.detach().cpu()
            class_counts += torch.bincount(labels, minlength=len(class_counts))
            class_correct += torch.bincount(labels[(pred == y).detach().cpu()], minlength=len(class_counts))
    result = {"test_loss": total_loss / max(total, 1), "test_accuracy": correct / max(total, 1)}
    if per_class and class_counts is not None:
        result.update(class_counts=class_counts.tolist(), class_correct=class_correct.tolist(),
                      class_accuracy=[int(c) / int(n) if n else None for c, n in zip(class_correct, class_counts)])
    return result
