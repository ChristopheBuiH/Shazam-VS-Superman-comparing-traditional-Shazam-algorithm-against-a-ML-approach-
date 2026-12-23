"""Neural audio fingerprint encoder and contrastive loss, after Chang et al. (2021).

Input: a 1 s log-mel segment, shape (1, 256 bands, 32 frames) (features.py).
  f: 8 separable convolution blocks. Each block is a 1x3 convolution along
     time (stride 2 in time) then a 3x1 convolution along frequency (stride 2
     in frequency), each followed by layer normalization and ReLU. Channels
     d, d, 2d, 2d, 4d, 4d, h, h shrink the input to a vector of h numbers.
  g: "divide and encode": the h numbers are cut into EMBEDDING_DIM groups,
     each group is mapped to one number by its own small two-layer network,
     and the result is L2-normalized: the fingerprint, EMBEDDING_DIM numbers.
Loss: NT-Xent. In a batch of N clean/noisy pairs, each segment must be closer
to its own pair than to the 2N - 2 other segments (temperature TEMPERATURE).

Settings as described in the paper (d = 128, h = 1024, u = 32, 128-d output,
temperature 0.05); details not stated there (padding, normalization layer)
are choices made here.
"""
import torch
import torch.nn.functional as F
from torch import nn

D = 128
H = 1024
U = 32
EMBEDDING_DIM = 128
TEMPERATURE = 0.05
CHANNELS = [D, D, 2 * D, 2 * D, 4 * D, 4 * D, H, H]


class SeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.time_conv = nn.Conv2d(in_channels, out_channels, (1, 3), stride=(1, 2), padding=(0, 1))
        self.freq_conv = nn.Conv2d(out_channels, out_channels, (3, 1), stride=(2, 1), padding=(1, 0))
        # One group: normalizes over channels, frequency and time, like layer normalization.
        self.norm1 = nn.GroupNorm(1, out_channels)
        self.norm2 = nn.GroupNorm(1, out_channels)

    def forward(self, x):
        x = F.relu(self.norm1(self.time_conv(x)))
        return F.relu(self.norm2(self.freq_conv(x)))


class DivideAndEncode(nn.Module):
    def __init__(self, in_dim=H, out_dim=EMBEDDING_DIM, hidden=U):
        super().__init__()
        self.groups, self.size = out_dim, in_dim // out_dim
        self.w1 = nn.Parameter(torch.randn(out_dim, self.size, hidden) / self.size**0.5)
        self.b1 = nn.Parameter(torch.zeros(out_dim, hidden))
        self.w2 = nn.Parameter(torch.randn(out_dim, hidden) / hidden**0.5)
        self.b2 = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        x = x.view(-1, self.groups, self.size)
        x = F.elu(torch.einsum("bgs,gsu->bgu", x, self.w1) + self.b1)
        return torch.einsum("bgu,gu->bg", x, self.w2) + self.b2


class FingerprintEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [1] + CHANNELS
        self.blocks = nn.Sequential(*(SeparableBlock(a, b) for a, b in zip(channels[:-1], channels[1:])))
        self.project = DivideAndEncode()

    def forward(self, x):
        """x: (batch, 1, 256, 32) log-mel -> (batch, EMBEDDING_DIM), unit length."""
        x = self.blocks(x).flatten(1)
        return F.normalize(self.project(x), dim=1)


def nt_xent(clean, noisy, temperature=TEMPERATURE):
    """Contrastive loss for N pairs: row i of clean and row i of noisy are a pair."""
    z = torch.cat([clean, noisy])
    similarity = z @ z.T / temperature
    # A segment is not its own pair. A large finite value rather than -inf:
    # same result, but DirectML's cross-entropy returns NaN on -inf.
    similarity.fill_diagonal_(-1e9)
    n = len(clean)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(similarity, targets)


TRIPLET_MARGIN = 0.4  # Chang et al.'s replication of Now Playing


def triplet_semihard(clean, noisy, margin=TRIPLET_MARGIN):
    """Online semi-hard triplet loss (FaceNet; Now Playing, as replicated by Chang et al.).

    Every crop is an anchor, its pair the positive, and the 2N - 2 other crops of the
    batch are the candidate negatives. Distance: squared Euclidean between unit vectors
    (= 2 - 2 cos). For each anchor the negative is the closest one that is farther than
    the positive (semi-hard); if there is none, the farthest of those closer than the
    positive (as tfa.losses.TripletSemiHardLoss). Loss: mean of max(d_ap - d_an + margin, 0).
    Masks are built by broadcasting, without in-place indexing (DirectML-friendly).
    """
    z = torch.cat([clean, noisy])
    n2 = len(z)
    distance = (2 - 2 * z @ z.T).clamp_min(0)
    rows = torch.arange(n2, device=z.device)
    partner = (rows + n2 // 2) % n2
    d_ap = distance.gather(1, partner[:, None])  # (2N, 1)
    negative = (rows[None, :] != rows[:, None]) & (rows[None, :] != partner[:, None])
    outside = negative & (distance > d_ap)
    farther = torch.where(outside, distance, torch.full_like(distance, 5.0)).min(1).values
    closer = torch.where(negative & ~outside, distance, torch.full_like(distance, -1.0)).max(1).values
    d_an = torch.where(outside.any(1), farther, closer)
    return F.relu(d_ap.squeeze(1) - d_an + margin).mean()


LOSSES = {"ntxent": nt_xent, "triplet": triplet_semihard}
