#!/usr/bin/env python3
"""
offsets.py  --  turn any ship's station offsets into a regular hull grid (20 stations x 21 points).

Works for any hull with station offsets (KCS, KVLCC2, JBC, Series 60 or your own design).

INPUT  (CSV, one row per point, half hull, any number of points per station, any number of stations):
    columns  x,y,z           x = along length, y = half-breadth (>= 0), z = height above keel
    or       station,x,y,z   if you want to name stations explicitly
  Typical sources: a published offsets table (half-breadths at stations x waterlines -> write one row per
  (station, waterline) entry), or points exported from Rhino / Maxsurf at station cuts.

OUTPUT (the format hullcore.io.load_hull reads): 6 header rows, then rows  0,0,0,x,y,z
  20 stations, each with 21 points at UNIFORM ARC LENGTH from the keel centreline to the top of the section,
  points listed station by station, z ascending.

Example
  python -m hullcore.offsets kcs_offsets.csv kcs_grid.csv --scale 31.6 --T 10.8 --name KCS

Station positions: 20 stations evenly from the aft-most to the fore-most input station, or from --x0 to --x1.
"""
import argparse

import numpy as np
import pandas as pd

S_OUT, P_OUT, M = 20, 21, 201          # output stations, points per station, internal arc resolution


def section_polyline(pts, add_centreline=True):
    """points of one station (k,2) as (y,z) -> ordered polyline from the keel up (z ascending, then y)."""
    y, z = np.abs(pts[:, 0]), pts[:, 1]
    o = np.lexsort((y, np.round(z, 6)))
    y, z = y[o], z[o]
    if add_centreline and y[0] > 1e-6:
        y, z = np.r_[0.0, y], np.r_[z[0], z]
    keep = np.r_[True, (np.abs(np.diff(y)) + np.abs(np.diff(z))) > 1e-9]   # drop duplicates
    return np.stack([y[keep], z[keep]], 1)


def resample_arc(poly, n):
    """polyline (k,2) -> n points at uniform arc length."""
    if len(poly) == 1:
        return np.repeat(poly, n, 0)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    c = np.r_[0.0, np.cumsum(seg)]
    if c[-1] <= 0:
        return np.repeat(poly[:1], n, 0)
    t = np.linspace(0, 1, n) * c[-1]
    return np.stack([np.interp(t, c, poly[:, 0]), np.interp(t, c, poly[:, 1])], 1)


def convert(df, scale=1.0, x0=None, x1=None, tol=1e-3, add_centreline=True):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    for c in ('x', 'y', 'z'):
        df[c] = pd.to_numeric(df[c], errors='coerce') * scale
    df = df.dropna(subset=['x', 'y', 'z'])
    key = df['station'] if 'station' in df.columns else (df['x'] / tol).round().astype(np.int64)
    stations = []
    for _, g in df.groupby(key):
        if len(g) < 2:
            continue
        poly = section_polyline(g[['y', 'z']].values, add_centreline)
        stations.append((g['x'].mean(), resample_arc(poly, M)))
    stations.sort(key=lambda s: s[0])
    if len(stations) < 2:
        raise SystemExit("need at least 2 stations with >= 2 points each")
    xs = np.array([s[0] for s in stations])
    secs = np.stack([s[1] for s in stations])                  # (n_in, M, 2)
    xa = xs[0] if x0 is None else x0 * scale
    xb = xs[-1] if x1 is None else x1 * scale
    if xa < xs[0] - 1e-6 or xb > xs[-1] + 1e-6:
        raise SystemExit(f"--x0/--x1 must lie inside the input stations ({xs[0]:.3f} .. {xs[-1]:.3f} after scaling)")
    out = np.zeros((S_OUT, P_OUT, 3))
    for i, x in enumerate(np.linspace(xa, xb, S_OUT)):
        j = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
        w = 0.0 if xs[j + 1] == xs[j] else (x - xs[j]) / (xs[j + 1] - xs[j])
        sec = (1 - w) * secs[j] + w * secs[j + 1]               # blend at equal arc fraction
        r = resample_arc(sec, P_OUT)
        out[i, :, 0], out[i, :, 1], out[i, :, 2] = x, r[:, 0], r[:, 1]
    out[..., 0] -= out[0, 0, 0]                                 # x from 0 at the first station
    return out


def hydro_check(H, T, rho=1.025):
    """quick check against the published displacement / Cb (trapezoid rule)."""
    trap = getattr(np, 'trapezoid', None) or np.trapz
    A = []
    for s in range(H.shape[0]):
        y, z = H[s, :, 1], H[s, :, 2]
        zc = np.minimum(z, T)
        yw = np.interp(T, z, y) if z.max() >= T else y[-1]
        yc = np.where(z > T, yw, y)
        A.append(2 * trap(yc, zc))
    A, x = np.array(A), H[:, 0, 0]
    V = trap(A, x)
    L, B = x[-1] - x[0], 2 * H[..., 1].max()
    return dict(L=L, B=B, T=T, D=H[..., 2].max(), V_t=V * rho, Cb=V / (L * B * T), LCB_frac=trap(A * x, x) / V / L)


def write_grid(H, path, name):
    rows = [[name, '', '', '', '', '']] + [[''] * 6] * 5
    rows += [[0, 0, 0, *H[s, p]] for s in range(H.shape[0]) for p in range(H.shape[1])]
    pd.DataFrame(rows).to_csv(path, header=False, index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--scale', type=float, default=1.0, help='multiply all coordinates (model -> full scale)')
    ap.add_argument('--x0', type=float, default=None, help='first output station x (input units, before scaling)')
    ap.add_argument('--x1', type=float, default=None, help='last output station x (input units, before scaling)')
    ap.add_argument('--T', type=float, default=None, help='design draft (full scale) for the hydrostatic check')
    ap.add_argument('--name', default='hull')
    ap.add_argument('--no-centreline', action='store_true', help='do not add a keel point at y = 0')
    a = ap.parse_args()
    H = convert(pd.read_csv(a.inp), a.scale, a.x0, a.x1, add_centreline=not a.no_centreline)
    write_grid(H, a.out, a.name)
    print(f"[ok] {a.out}: {H.shape[0]} stations x {H.shape[1]} points")
    if a.T:
        h = hydro_check(H, a.T)
        print("     " + "  ".join(f"{k}={v:.4g}" for k, v in h.items()))
        print("     compare V / Cb with the published values; a big gap means wrong units, scale or station range")
