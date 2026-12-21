from torch import nn

from models.dip import block


class InpaintingDIP(nn.Sequential):
    def __init__(self):
        widths = [16, 32, 64, 128, 128, 128]
        layers = []
        cin = 32

        # Encoder
        for cout in widths:
            layers.append(block(cin, cout, k=3, stride=2))
            layers.append(block(cout, cout, k=3))
            cin = cout

        # Decoder without skip connections
        for cout in reversed(widths):
            layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
            layers.append(nn.BatchNorm2d(cin))
            layers.append(block(cin, cout, k=5))
            layers.append(block(cout, cout, k=1))
            cin = cout

        layers.append(nn.Conv2d(cin, 3, kernel_size=1))
        layers.append(nn.Sigmoid())
        super().__init__(*layers)
