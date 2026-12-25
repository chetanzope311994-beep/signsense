"""A small residual network whose decisions can be split up exactly.

The last layers are an average over positions followed by one linear layer. A
class score is therefore a plain sum over the 6x6 feature map, so the heatmap is
the calculation itself and not an estimate of it.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

CLASSES = 43


class Block(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(outputs)
        self.skip = (
            nn.Identity()
            if stride == 1 and inputs == outputs
            else nn.Sequential(nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm2d(outputs))
        )

    def forward(self, x: Tensor) -> Tensor:
        out = F.relu(self.norm1(self.conv1(x)))
        return F.relu(self.norm2(self.conv2(out)) + self.skip(x))


class SignNet(nn.Module):
    """Input: float RGB in [0, 1], shape (N, 3, 48, 48)."""

    def __init__(self, width: int = 24) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 5, 2, 2, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            Block(width, width),
            Block(width, width * 2, stride=2),
            Block(width * 2, width * 4, stride=2),
        )
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(width * 4, CLASSES)

    def _maps(self, x: Tensor) -> Tensor:
        # Standardise each image, so overall brightness and contrast matter less.
        mean = x.mean((1, 2, 3), keepdim=True)
        spread = x.std((1, 2, 3), keepdim=True).clamp_min(0.05)
        return self.features((x - mean) / spread)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.dropout(self._maps(x).mean((2, 3))))

    @torch.no_grad()
    def explain(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return class scores and each position's share of every class score.

        In eval mode, ``evidence.sum((2, 3)) + head.bias`` equals the scores.
        """
        maps = self._maps(x)
        evidence = torch.einsum("ck,nkhw->nchw", self.head.weight, maps) / (maps.shape[2] * maps.shape[3])
        return evidence.sum((2, 3)) + self.head.bias, evidence
