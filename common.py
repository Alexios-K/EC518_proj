"""Shared model + normalization for train.py / eval.py."""
import torch
import torch.nn as nn

IMG = 96
CROP = 84  # random crop at train time, center crop at eval (same as Diffusion Policy on PushT)


def conv_block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class Policy(nn.Module):
    """Small CNN on the 84x84 image + agent position -> MLP -> k x 2 actions (normalized to [-1, 1])."""

    def __init__(self, k, feat=256, hidden=512):
        super().__init__()
        self.k = k
        self.cnn = nn.Sequential(          # 84 -> 84 -> 42 -> 21 -> 11 -> 6
            conv_block(3, 32, 1),
            conv_block(32, 64, 2),
            conv_block(64, 128, 2),
            conv_block(128, 256, 2),
            conv_block(256, 256, 2),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, feat),
            nn.ReLU(inplace=True),
        )
        # the head is built last, so every k gets identical CNN/hidden init under the same seed;
        # only the output layer's shape differs.
        self.head = nn.Sequential(
            nn.Linear(feat + 2, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, k * 2),
        )

    def forward(self, img, pos):
        """img: (B,3,84,84) float in [0,1]; pos: (B,2) normalized. Returns (B,k,2) normalized actions."""
        z = self.cnn(img - 0.5)
        return self.head(torch.cat([z, pos], -1)).view(-1, self.k, 2)


class MinMax:
    """Map each dim to [-1, 1] using dataset min/max (Diffusion-Policy style)."""

    def __init__(self, lo, hi):
        self.lo = torch.as_tensor(lo, dtype=torch.float32)
        self.hi = torch.as_tensor(hi, dtype=torch.float32)

    def to(self, dev):
        self.lo, self.hi = self.lo.to(dev), self.hi.to(dev)
        return self

    def norm(self, x):
        return (x - self.lo) / (self.hi - self.lo) * 2 - 1

    def unnorm(self, x):
        return (x + 1) / 2 * (self.hi - self.lo) + self.lo

    def state_dict(self):
        return {"lo": self.lo.cpu(), "hi": self.hi.cpu()}
