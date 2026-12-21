import torch
from torch import nn

from models.dip import block


class Scale(nn.Module):
    def __init__(self, cin, depth, k):
        super().__init__()

        # Skip connection
        self.skip = block(cin, k, k=1) if k else None

        # Down-sampling
        self.down = nn.Sequential(
            block(cin, 128, stride=2),
            block(128, 128)
        )

        # Up-sampling
        self.up = nn.Upsample(
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        # Feature fusion
        self.fuse = nn.Sequential(
            nn.BatchNorm2d(128 + k),
            block(128 + k, 128),
            block(128, 128, k=1)
        )

        # Deeper scale
        self.inner = (
            Scale(128, depth - 1, k)
            if depth > 1
            else nn.Identity()
        )

    def forward(self, x):
        h = self.down(x)
        h = self.inner(h)
        h = self.up(h)

        if self.skip is not None:
            h = torch.cat([self.skip(x), h], dim=1)

        return self.fuse(h)


class DIPEnhanced(nn.Module):
    def __init__(self, skip_channels=4):
        super().__init__()

        self.body = Scale(32, 5, skip_channels)

        self.out = nn.Sequential(
            nn.Conv2d(128, 3, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        return self.out(self.body(z))
