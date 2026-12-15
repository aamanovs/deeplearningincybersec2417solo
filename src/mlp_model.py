import torch
import torch.nn as nn


class MLP(nn.Module):
    """Feed-forward intrusion detector: n_in -> 256 -> 128 -> 64 -> 1 logit."""

    def __init__(self, n_in: int, hidden=(256, 128, 64), p_drop: float = 0.2):
        super().__init__()
        layers, d_prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(d_prev, h), nn.ReLU(), nn.Dropout(p_drop)]
            d_prev = h
        layers.append(nn.Linear(d_prev, 1))        # raw logit; the sigmoid is inside the loss
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
