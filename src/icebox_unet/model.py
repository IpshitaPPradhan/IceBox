"""U-Net with four down-sampling levels."""

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions, each followed by group normalisation (one group) and ReLU."""

    def __init__(self, c_in: int, c_out: int) -> None:
        """Build the block."""
        layers = []
        for c in (c_in, c_out):
            layers += [
                nn.Conv2d(c, c_out, 3, padding=1, bias=False),
                nn.GroupNorm(1, c_out),
                nn.ReLU(inplace=True),
            ]
        super().__init__(*layers)


class UNet(nn.Module):
    """Encoder-decoder with skip connections, average pooling and transposed convolutions.

    Channels are `base * 2**level` on the encoder side and `base * 2**depth` in the bottleneck.
    Input height and width must be divisible by `2**depth`.
    """

    def __init__(
        self, in_channels: int = 7, out_channels: int = 2, base: int = 16, depth: int = 4
    ) -> None:
        """Build the network."""
        super().__init__()
        widths = [base * 2**k for k in range(depth + 1)]
        self.depth = depth
        self.encoders = nn.ModuleList()
        c = in_channels
        for w in widths[:-1]:
            self.encoders.append(ConvBlock(c, w))
            c = w
        self.pool = nn.AvgPool2d(2)
        self.bottleneck = ConvBlock(widths[-2], widths[-1])
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for w_low, w in zip(widths[:0:-1], widths[-2::-1], strict=True):
            self.ups.append(nn.ConvTranspose2d(w_low, w, 2, stride=2))
            self.decoders.append(ConvBlock(2 * w, w))
        self.head = nn.Conv2d(widths[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the output field."""
        assert x.shape[-1] % 2**self.depth == 0 and x.shape[-2] % 2**self.depth == 0, (
            f"size {tuple(x.shape[-2:])}"
        )
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            x = decoder(torch.cat([up(x), skip], dim=1))
        return self.head(x)
