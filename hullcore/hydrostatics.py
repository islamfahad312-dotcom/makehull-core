"""Batched, differentiable hydrostatics of a half hull (PyTorch)."""
import torch

RHO = 1.025                              # sea water, t/m^3


def hydro(hull, T, rho=RHO):
    """hull (B,S,P,3) physical half hull, z ascending per station; T (B,) draft.
    Waterline half-breadth is INTERPOLATED, so the straddling segment is exact."""
    x, y, z = hull.unbind(-1)
    Tb = T.view(-1, 1, 1)
    xs = x.mean(-1)                                           # (B,S)
    idx = ((z <= Tb).sum(-1) - 1).clamp(0, z.shape[-1] - 2)             # (B,S)

    def g(a, i):
        return torch.gather(a, 2, i.unsqueeze(-1)).squeeze(-1)
    z0, z1, y0, y1 = g(z, idx), g(z, idx + 1), g(y, idx), g(y, idx + 1)
    w = ((T.view(-1, 1) - z0) / (z1 - z0).clamp(min=1e-6)).clamp(0, 1)
    yw = y0 + w * (y1 - y0)                                   # (B,S)
    zc = torch.minimum(z, Tb)
    yc = torch.where(z > Tb, yw.unsqueeze(-1), y)
    dz = (zc[..., 1:] - zc[..., :-1]).clamp(min=0)
    A = 2.0 * (0.5 * (yc[..., 1:] + yc[..., :-1]) * dz).sum(-1)   # (B,S)
    dx = xs[:, 1:] - xs[:, :-1]
    Vm = ((A[:, 1:] + A[:, :-1]) / 2 * dx).sum(1)
    mom = ((A[:, 1:] * xs[:, 1:] + A[:, :-1] * xs[:, :-1]) / 2 * dx).sum(1)
    L = xs.amax(1) - xs.amin(1)
    B = 2.0 * y.amax((1, 2))
    Bwl = 2.0 * yw.amax(1)
    Amax = A.amax(1)
    return dict(
        V=Vm * rho, LCB=mom / Vm.clamp(min=1e-6) - xs.amin(1), L=L, B=B, A=A, yw=yw,
        Cb=Vm / (L * B * T), Cp=Vm / (Amax * L + 1e-8), Cm=Amax / (Bwl * T + 1e-8),
        Cwp=2.0 * torch.trapezoid(yw, xs, dim=1) / (L * Bwl + 1e-8))


def wetted_surface(ph, T):
    """ph (K,S,P,3) physical half hull, z ascending per station. Girth below the waterline is integrated
    along each section and then along the length; both sides are counted."""
    x, y, z = ph.unbind(-1)
    Tb = T.view(-1, 1, 1)
    idx = ((z <= Tb).sum(-1) - 1).clamp(0, z.shape[-1] - 2)
    gat = lambda a_, i: torch.gather(a_, 2, i.unsqueeze(-1)).squeeze(-1)
    z0, z1, y0, y1 = gat(z, idx), gat(z, idx + 1), gat(y, idx), gat(y, idx + 1)
    w = ((T.view(-1, 1) - z0) / (z1 - z0).clamp(min=1e-6)).clamp(0, 1)
    yw = y0 + w * (y1 - y0)
    zc = torch.minimum(z, Tb)
    yc = torch.where(z > Tb, yw.unsqueeze(-1), y)
    girth = torch.sqrt((yc[..., 1:] - yc[..., :-1]) ** 2 + (zc[..., 1:] - zc[..., :-1]) ** 2).sum(-1)
    xs = x.mean(-1)
    return 2.0 * torch.trapezoid(girth, xs, dim=1)
