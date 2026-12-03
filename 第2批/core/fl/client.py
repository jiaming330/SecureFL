from dataclasses import dataclass
from typing import Dict
import torch
from torch.utils.data import DataLoader

from models import build_model
from utils.flatten import clone_state_dict, state_delta, state_dict_to_vector


@dataclass
class ClientUpdate:
    client_id: int
    vector: torch.Tensor
    num_samples: int
    train_loss: float


class FLClient:
    def __init__(self, client_id: int, train_dataset, model_name: str, num_classes: int, device: str, batch_size: int, lr: float, local_epochs: int):
        self.client_id = int(client_id)
        self.train_dataset = train_dataset
        self.model_name = model_name
        self.num_classes = int(num_classes)
        self.device = device
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.local_epochs = int(local_epochs)

    def local_train(self, global_state: Dict[str, torch.Tensor]) -> ClientUpdate:
        model = build_model(self.model_name, self.num_classes).to(self.device)
        model.load_state_dict(global_state, strict=True)
        model.train()
        loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr, momentum=0.9)

        total_loss = 0.0
        total_seen = 0
        for _ in range(self.local_epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                bs = int(y.numel())
                total_loss += float(loss.item()) * bs
                total_seen += bs

        local_state = clone_state_dict(model.cpu().state_dict())
        delta_state = state_delta(local_state, clone_state_dict(global_state))
        delta_vec = state_dict_to_vector(delta_state)
        return ClientUpdate(
            client_id=self.client_id,
            vector=delta_vec,
            num_samples=len(self.train_dataset),
            train_loss=total_loss / max(total_seen, 1),
        )
