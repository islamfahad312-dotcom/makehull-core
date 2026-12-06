import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hullcore import MPStack, build_edges, holtrop, hydro, load_hull, node_pos, wetted_surface  # noqa: E402


def box(L=100.0, B=20.0, T=8.0, D=12.0, S=20, P=21):
    """Box barge: bottom from the centreline to the side, then straight up."""
    nb = 6
    y = np.r_[np.linspace(0, B / 2, nb), np.full(P - nb, B / 2)]
    z = np.r_[np.zeros(nb), np.linspace(0, D, P - nb + 1)[1:]]
    h = np.stack([np.stack([np.full(P, x), y, z], -1) for x in np.linspace(0, L, S)])
    return torch.tensor(h, dtype=torch.float64).unsqueeze(0), torch.tensor([T], dtype=torch.float64)


def test_box_barge_matches_hand_calculation():
    H, T = box()
    h = hydro(H, T)
    assert h["V"].item() == pytest.approx(100 * 20 * 8 * 1.025, rel=1e-6)
    assert h["LCB"].item() == pytest.approx(50.0, rel=1e-6)
    for k in ("Cb", "Cp", "Cm", "Cwp"):
        assert h[k].item() == pytest.approx(1.0, rel=1e-6)
    assert wetted_surface(H, T).item() == pytest.approx(100 * (20 + 2 * 8), rel=1e-6)   # ends not included


def test_hydrostatics_are_differentiable():
    H, T = box()
    H.requires_grad_(True)
    hydro(H, T)["V"].sum().backward()
    assert torch.isfinite(H.grad).all() and H.grad[..., 1].abs().sum() > 0


# displacement of the 600-ft ships, Todd (1963), in tonnes
@pytest.mark.parametrize("tag,T,disp", [("060", 9.754, 26772), ("065", 10.101, 31037), ("070", 10.452, 35855),
                                        ("075", 10.836, 41315), ("080", 11.256, 47525)])
def test_series60_displacement_within_one_percent(tag, T, disp):
    H = torch.tensor(load_hull(ROOT / f"data/series60/S60_Cb{tag}.csv")).unsqueeze(0)
    assert H.shape == (1, 20, 21, 3)
    assert hydro(H, torch.tensor([T]))["V"].item() == pytest.approx(disp, rel=0.01)


def test_holtrop_1982_worked_example():
    r = holtrop(L=205.0, B=32.0, T=10.0, vol=37500.0, Cp=0.5833, Cm=0.98, Cwp=0.75, lcb=-0.75, S=7381.45,
                V=25 * 0.5144, Abt=20.0, hB=4.0, At=16.0, Cstern=10.0, S_app=50.0, k2=1.5, iE=12.08)
    assert r["RF"] / 1e3 == pytest.approx(869.63, rel=0.005)
    assert r["RW"] / 1e3 == pytest.approx(557.11, rel=0.005)
    assert r["RT"] / 1e3 == pytest.approx(1793, rel=0.015)


def test_graph_and_message_passing():
    S = 20
    e = build_edges(S)
    assert e.shape == (2, 2 * (S * 20 + (S - 1) * 21))
    assert node_pos(S).shape == (S * 21, 2)
    net = MPStack(S, hid=16, layers=2, ctx_dim=5)
    out = net(torch.randn(3, S * 21, 16), torch.randn(3, 5))
    assert out.shape == (3, S * 21, 16) and torch.isfinite(out).all()
