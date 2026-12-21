import torch
from torch import nn


def block(cin, cout, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(
            cin, cout,
            kernel_size=k,
            stride=stride,
            padding=k // 2,
            padding_mode="reflect",
            bias=True
        ),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.2, inplace=True)
    )


class Scale(nn.Module):
    def __init__(self, cin, depth):
        super().__init__()

        # Skip connection
        self.skip = block(cin, 4, k=1)

        # Down-sampling
        self.down = nn.Sequential(
            block(cin, 128, stride=2),
            block(128, 128)
        )

        # Up-sampling
        self.up = nn.Upsample(
            scale_factor=2,
            mode='bilinear',
            align_corners=False
        )

        # Feature fusion
        self.fuse = nn.Sequential(
            nn.BatchNorm2d(132),
            block(132, 128),
            block(128, 128, k=1)
        )

        # Deeper scale
        self.inner = (
            Scale(128, depth - 1)
            if depth > 1
            else nn.Identity()
        )

    def forward(self, x):
        s = self.skip(x)

        h = self.down(x)
        h = self.inner(h)
        h = self.up(h)

        return self.fuse(torch.cat([s, h], dim=1))


class DIP(nn.Module):
    def __init__(self):
        super().__init__()

        self.body = Scale(32, 5)

        self.out = nn.Sequential(
            nn.Conv2d(128, 3, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        return self.out(self.body(z))
