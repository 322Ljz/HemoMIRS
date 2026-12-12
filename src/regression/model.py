"""Standalone Adaptive Scratch regression; historical initialization order preserved."""
import torch
from torch import nn


class Refinement(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = nn.Sequential(nn.Linear(128, 16), nn.GELU(), nn.Linear(16, 128))
        self.position = nn.ModuleList([nn.Conv1d(2, 1, k, padding=k // 2) for k in (3, 5)])

    def forward(self, z, pad):
        mask = pad[..., None]
        z = z.masked_fill(mask, 0)
        mean = z.sum(1) / (~pad).sum(1)[:, None]
        maximum = z.masked_fill(mask, -torch.inf).amax(1)
        gate = torch.tanh(self.channel(mean) + self.channel(maximum))
        z = (z + .1 * gate[:, None] * z).masked_fill(mask, 0)
        stats = torch.stack([z.mean(-1), z.amax(-1)], 1).masked_fill(pad[:, None], 0)
        gate = torch.tanh(sum(conv(stats) for conv in self.position) / 2).transpose(1, 2)
        return (z + .1 * gate * z).masked_fill(mask, 0)


class ScratchAdaptiveRegressor(nn.Module):
    def __init__(self, projection_dim=128, hidden_dim=64, dropout=0.2):
        super().__init__()
        if (projection_dim, hidden_dim, dropout) != (128, 64, .2):
            raise ValueError("Faithful B5 uses the original128/64/dropout.2")
        # Preserve the original construction order, including its RNG draws.
        self.project = nn.Sequential(nn.Linear(320, 128), nn.LayerNorm(128), nn.GELU())
        self.classifier = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, 2))
        self.layer_logits = nn.Parameter(torch.zeros(3))
        self.refine = Refinement()
        self.channels = [0, 1, 2]
        attribute_mask = torch.zeros(17, dtype=torch.bool)
        attribute_mask[self.channels] = True
        self.register_buffer('attribute_mask', attribute_mask)
        self.register_buffer('attribute_center', torch.tensor([1/3]*3 + [1/8]*8 + [.5]*2 + [0.]*4))
        self.local_encoder = nn.Sequential(nn.Linear(128, 32), nn.LayerNorm(32), nn.GELU())
        self.local_conv = nn.Conv1d(32, 32, 3, padding=1, groups=32)
        self.structure_encoder = nn.Sequential(nn.Linear(17, 32), nn.GELU(), nn.Linear(32, 64))
        self.fusion_up = nn.Linear(32, 128, bias=False)
        self.fusion_gate = nn.Parameter(torch.full((128,), -2.))
        # Constant initialization consumes no RNG; all shared B5 weights stay identical.
        self.pool_logits = nn.Parameter(torch.full((128,), -2.))
        # Consume the original temporary 64->2 initialization above, then replace it.
        # This preserves every parameter AND the post-construction RNG state.
        self.classifier[-1] = nn.Linear(64, 1)

    def pool(self, z, pad):
        """Mean + bounded peak/distribution mixture, both [B,128]."""
        lengths = (~pad).sum(1)[:, None]
        valid_z = z.masked_fill(pad[..., None], -torch.inf)
        peak = valid_z.amax(1)
        # Subtract peak for stable signed inputs; normalize by real length only.
        log_mean_exp = peak + torch.logsumexp(valid_z - peak[:, None], dim=1) - lengths.to(z.dtype).log()
        evidence = peak + self.pool_logits.sigmoid() * (log_mean_exp - peak)
        mean = z.masked_fill(pad[..., None], 0).sum(1) / lengths
        return torch.cat([mean, evidence], -1)

    def forward(self, esm, mask, structure=None):
        assert esm.ndim == 4 and esm.shape[-2:] == (3, 320), "Expected [B,L,3,320]"
        pad = mask  # True denotes right-padding; data alignment is checked in util/data.py.
        assert pad.dtype == torch.bool and pad.shape == esm.shape[:2]
        assert (~pad).any(1).all() and structure is not None, "Need real residues and explicit structure masks"
        values, valid, available = structure['values'], structure['valid_mask'], structure['available']
        active = ~pad & available[:, None]
        x = esm.masked_fill(pad[..., None, None], 0)
        alpha = self.layer_logits.softmax(-1)
        # [B,L,3,320] -> [B,L,320]; preserve the original centered arithmetic.
        raw = (x[:, :, 0] + x[:, :, 1] + x[:, :, 2]) / 3
        mixed = raw + ((alpha - 1/3)[None, None, :, None] * x).sum(2)
        # Projection/refinement: [B,L,320] -> [B,L,128].
        z = self.refine(self.project(mixed).masked_fill(pad[..., None], 0), pad)
        s = values.masked_fill(~active[..., None] | ~self.attribute_mask, 0)
        s = (s - self.attribute_center).masked_fill(~active[..., None] | ~self.attribute_mask, 0)
        local = self.local_encoder(z).masked_fill(pad[..., None], 0)
        local = torch.nn.functional.gelu(self.local_conv(local.transpose(1, 2)).transpose(1, 2)).masked_fill(pad[..., None], 0)
        modulation = self.structure_encoder(s).tanh()
        gamma, beta = modulation.chunk(2, -1)
        update = self.fusion_gate.sigmoid() * self.fusion_up(gamma * local + beta)
        z = (z + update.masked_fill(~active[..., None], 0)).masked_fill(pad[..., None], 0)
        pooled = self.pool(z, pad)  # [B,L,128] -> [B,256]
        return self.classifier(pooled)
