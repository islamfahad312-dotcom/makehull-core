"""A hull as a graph: stations x points grid, and a FiLM-conditioned message-passing stack."""
import torch
import torch.nn as nn

P = 21                                   # points per station


def build_edges(S):
    e = []
    for s in range(S):
        for i in range(P - 1):
            a, b = s * P + i, s * P + i + 1
            e += [[a, b], [b, a]]
    for s in range(S - 1):
        for i in range(P):
            a, b = s * P + i, (s + 1) * P + i
            e += [[a, b], [b, a]]
    return torch.tensor(e, dtype=torch.long).T


def node_pos(S):
    s_idx = torch.arange(S).view(S, 1).expand(S, P) / (S - 1)
    p_idx = torch.arange(P).view(1, P).expand(S, P) / (P - 1)
    return torch.stack([s_idx, p_idx], -1).reshape(S * P, 2)


class MPStack(nn.Module):
    """message passing over the 20x21 grid graph, FiLM-conditioned on a context vector."""
    def __init__(self, S, hid, layers, ctx_dim):
        super().__init__()
        ei = build_edges(S)
        self.register_buffer('src', ei[0])
        self.register_buffer('dst', ei[1])
        deg = torch.zeros(S * P).index_add_(0, ei[1], torch.ones(ei.shape[1]))
        self.register_buffer('deg', deg.clamp(min=1).view(1, -1, 1))
        self.film = nn.ModuleList([nn.Linear(ctx_dim, 2 * hid) for _ in range(layers)])
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(),
                                                nn.Linear(hid, hid)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.glob = nn.ModuleList([nn.Linear(hid, hid) for _ in range(layers)])

    def forward(self, h, ctx):
        for film, msg, norm, glob in zip(self.film, self.msg, self.norms, self.glob):
            m = msg(torch.cat([h[:, self.src], h[:, self.dst]], -1))
            agg = torch.zeros_like(h).index_add_(1, self.dst, m) / self.deg
            h = norm(h + agg)
            h = h + glob(h.mean(1, keepdim=True))      # graph-level context (whole-hull info)
            gam, bet = film(ctx).chunk(2, -1)
            h = h * (1 + gam.unsqueeze(1)) + bet.unsqueeze(1)
        return h
