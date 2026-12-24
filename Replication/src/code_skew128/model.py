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

class BasicBlock(nn.Module):

    def __init__(self, c_in, c_out, stride):
        super().__init__()
        groups_out = c_out // 4
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups_out, c_out, affine=True)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups_out, c_out, affine=True)
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(groups_out, c_out, affine=True),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        out = torch.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return torch.relu(out + self.skip(x))

class RN8GN(nn.Module):

    def __init__(self):
        super().__init__()
        self.stem_conv = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_gn = nn.GroupNorm(4, 16, affine=True)
        self.block1 = BasicBlock(16, 16, stride=1)
        self.block2 = BasicBlock(16, 32, stride=2)
        self.block3 = BasicBlock(32, 64, stride=2)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.stem_gn(self.stem_conv(x)))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.mean(dim=(2, 3))
        return self.fc(x)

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
