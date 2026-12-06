"""Hydrostatics and calm-water resistance of the five Series 60 parent hulls, with a body plan and resistance figure.

    python examples/series60_report.py            # writes docs/series60.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hullcore import holtrop, hydro, load_hull, wetted_surface  # noqa: E402

DRAFT = {"060": 9.754, "065": 10.101, "070": 10.452, "075": 10.836, "080": 11.256}   # m, 600-ft ships
KNOTS = np.linspace(10, 18, 33)


def analyse(tag):
    T = torch.tensor([DRAFT[tag]])
    hull = load_hull(ROOT / f"data/series60/S60_Cb{tag}.csv")
    H = torch.tensor(hull).unsqueeze(0)
    h = {k: v[0].item() for k, v in hydro(H, T).items() if k not in ("A", "yw")}
    S = wetted_surface(H, T)[0].item()
    r = holtrop(L=h["L"], B=h["B"], T=DRAFT[tag], vol=h["V"] / 1.025, Cp=h["Cp"], Cm=h["Cm"], Cwp=h["Cwp"],
                lcb=100 * (h["LCB"] / h["L"] - 0.5), S=S, V=KNOTS * 0.5144)
    return hull, h, S, r


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(DRAFT)))
    print("hull   L(m)    B(m)   T(m)   disp(t)   Cb     Cp     Cm     Cwp    S(m2)   RT@15kn(kN)")
    for tag, c in zip(DRAFT, colors):
        hull, h, S, r = analyse(tag)
        rt = np.interp(15, KNOTS, r["RT"]) / 1e3
        print(f"Cb{tag}  {h['L']:.2f}  {h['B']:.2f}  {DRAFT[tag]:.2f}  {h['V']:7.0f}  {h['Cb']:.3f}  {h['Cp']:.3f}  "
              f"{h['Cm']:.3f}  {h['Cwp']:.3f}  {S:6.0f}  {rt:8.0f}")
        b.plot(KNOTS, r["RT"] / 1e3, color=c, label=f"Cb 0.{tag[1:]}")
        if tag == "070":
            for s, sec in enumerate(hull):
                side = 1 if s >= len(hull) / 2 else -1          # forebody right, afterbody left
                a.plot(side * sec[:, 1], sec[:, 2], color="#1f4e79", lw=1)
            a.axhline(DRAFT[tag], color="#c0392b", lw=0.8, ls="--")
    a.set(title="Series 60, Cb 0.70: body plan", xlabel="half-breadth (m)", ylabel="height (m)", aspect="equal")
    b.set(title="Calm-water resistance (Holtrop-Mennen)", xlabel="speed (knots)", ylabel="total resistance (kN)")
    b.legend(frameon=False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    out = ROOT / "docs/series60.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
