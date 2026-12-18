import torch
from torch import nn


class DriftNet(nn.Module):
    """A translation and a time-dependent residual field for one source."""

    def __init__(self, source, hidden=16):
        super().__init__()
        self.register_buffer("source", source)
        self.mean = nn.Parameter(torch.zeros_like(source))
        channels = source.shape[1]
        self.net = nn.Sequential(
            nn.Conv2d(2 * channels + 1, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, time):
        time_map = time.expand_as(z[:, :1])
        features = torch.cat((z, self.source.expand_as(z), time_map), dim=1)
        return self.mean + self.net(features)
