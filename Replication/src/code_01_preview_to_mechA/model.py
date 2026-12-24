import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import torch.nn as nn

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(2048, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(torch.relu(self.gn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.gn2(self.conv2(x))))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def create_initialized_model(device):
    torch.manual_seed(2026)
    model = SmallCNN().to(device)
    buffers = list(model.buffers())
    if buffers:
        raise RuntimeError(f"model has buffers: {[b.shape for b in buffers]}")
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 32, 32, device=device))
    if out.shape != (2, 10):
        raise RuntimeError(f"unexpected logits shape {tuple(out.shape)}")
    return model

def flatten_params(model) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

def load_params(model, theta: torch.Tensor) -> None:
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(theta[offset : offset + n].view_as(p))
        offset += n
    if offset != theta.numel():
        raise RuntimeError(f"theta numel {theta.numel()} != parameters {offset}")
    model.zero_grad(set_to_none=True)
