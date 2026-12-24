import torch
import torch.nn as nn

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 62)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

HEAD = ("fc2.weight", "fc2.bias")

def param_slices(model):
    offset = 0
    rows = []
    for name, param in model.named_parameters():
        rows.append((name, offset, offset + int(param.numel()), tuple(param.shape)))
        offset += int(param.numel())
    return rows

def check_model(model):
    named = dict(model.named_parameters())
    if tuple(named["fc2.weight"].shape) != (62, 512) or tuple(named["fc2.bias"].shape) != (62,):
        raise RuntimeError(f"head shape is not fc2 [62, 512] and [62]: {tuple(named['fc2.weight'].shape)} {tuple(named['fc2.bias'].shape)}")
    total = sum(int(p.numel()) for p in model.parameters())
    head = int(named["fc2.weight"].numel()) + int(named["fc2.bias"].numel())
    if total != 608702 or head != 31806:
        raise RuntimeError(f"parameter count {total}, head {head}")
    names = [name for name, _s, _e, _shape in param_slices(model)]
    if set(HEAD) - set(names):
        raise RuntimeError("classification head is missing")
    return total, head
