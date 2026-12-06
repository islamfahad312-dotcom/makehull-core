#!/usr/bin/env python3
"""
build_series60.py -- Series 60 parent hulls (Todd 1963, DTMB Report 1712, Tables 3-7) -> 20 x 21 point CSVs.

Source  : F. H. Todd, "Series 60 - Methodical experiments with models of single-screw merchant ships",
          David Taylor Model Basin Report 1712, July 1963 (DTIC AD0419990).
Offsets : Tables 3-7, half-breadths as a fraction of the maximum half-breadth on each waterline
          (row 'Max. half beam' gives that maximum as a fraction of B/2), at 25 stations FP(0) ... AP(20)
          and at the baseline ('Tan.', flat of bottom) + waterlines 0.075 ... 1.50 x draft.
Scale   : 600-ft ships of Table 39 (LBP 600 ft, B and draft H per Cb).
Frame   : x = 0 at AP, bow at high x; y half-breadth; z up from the keel; metres.
          Hull from AP to FP (LBP), sides to 1.5 x draft (D/T = 1.5, the highest tabulated waterline).

Checks printed for every hull (they catch transcription errors):
  1. section area to 1.00 WL from the transcribed offsets vs the table's own 'area as fraction of max area' column
  2. Cb, LCB and displacement of the finished 20 x 21 hull vs Table 2 / Table 39.
"""
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from hullcore import offsets as O2H                  # noqa: E402

FT = 0.3048
WL = np.array([0.0, 0.075, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50])      # z / draft ('Tan.' = baseline)
# Table 39 (600-ft ships) and Table 2 (LCB, % LBP from midship, + = forward)
SHIPS = {
    0.60: dict(file='t3_cb060.txt', model='4210W', B=80.00, H=32.00, disp_LT=26349, lcb_pct=-1.5),
    0.65: dict(file='t4_cb065.txt', model='4211W', B=82.76, H=33.14, disp_LT=30547, lcb_pct=-0.5),
    0.70: dict(file='t5_cb070.txt', model='4212W', B=85.71, H=34.29, disp_LT=35289, lcb_pct=0.5),
    0.75: dict(file='t6_cb075.txt', model='4213W', B=88.89, H=35.55, disp_LT=40662, lcb_pct=1.5),
    0.80: dict(file='t7_cb080.txt', model='4214W-B4', B=92.31, H=36.93, disp_LT=46774, lcb_pct=2.5),
}
LBP_FT = 600.0
trap = getattr(np, 'trapezoid', None) or np.trapz


def read_table(path):
    rows, mx = [], None
    for line in open(path):
        line = line.split('#')[0].strip()
        if not line:
            continue
        p = line.split()
        if p[0] == 'MAX':
            mx = np.array([float(v) for v in p[1:9]])
        else:
            rows.append([float(v) for v in p])
    a = np.array(rows)
    return a[:, 0], a[:, 1:9], a[:, 9], mx            # station no., fractions, area column, max half beam


def area_check(sta, frac, area_col, mx):
    """section area to WL 1.00 (trapezoid over the tabulated points) as fraction of the max; vs the table column."""
    hb = frac * mx                                      # fraction of B/2
    a = np.array([2 * trap(hb[i, :6], WL[:6]) for i in range(len(sta))])
    a = a / a.max()
    return a, a - area_col


def build(cb, spec, outdir):
    sta, frac, area_col, mx = read_table(os.path.join(HERE, spec['file']))
    a_calc, a_err = area_check(sta, frac, area_col, mx)
    L, B, T = LBP_FT * FT, spec['B'] * FT, spec['H'] * FT
    # smooth (monotone cubic, no overshoot) interpolation instead of straight lines: along the length on every
    # waterline, then up every section. Straight lines cut the bilge corner and lose ~1-1.6 % displacement.
    xs_in = (20.0 - sta) / 20.0 * L                      # AP (sta 20) at x = 0, FP (sta 0) at x = L
    o = np.argsort(xs_in)
    hb = (frac * mx * B / 2)[o]                          # half-breadths in metres, (n_sta, 8), AP first
    x_out = np.linspace(0, L, 20)
    y_wl = np.stack([PchipInterpolator(xs_in[o], hb[:, j])(x_out) for j in range(len(WL))], 1)   # (20, 8)
    z_f = np.linspace(0, 1.5 * T, 91)
    pts = []
    for i, x in enumerate(x_out):
        y_f = np.clip(PchipInterpolator(WL * T, y_wl[i])(z_f), 0, None)
        pts += [[x, y, z] for y, z in zip(y_f, z_f)]
    df = pd.DataFrame(pts, columns=['x', 'y', 'z'])
    name = f"S60_Cb{int(round(cb * 100)):03d}"
    raw = os.path.join(outdir, f"{name}_offsets_xyz.csv")
    df.to_csv(raw, index=False)
    H = O2H.convert(df)                                  # 20 stations AP..FP, 21 arc-length points each
    out = os.path.join(outdir, f"{name}.csv")
    O2H.write_grid(H, out, f"Series 60 parent Cb {cb:.2f} (model {spec['model']}), Todd 1963 Table "
                              f"{spec['file'][1]}, 600-ft ship")
    h = O2H.hydro_check(H, T)
    rep_t = spec['disp_LT'] * 1.016047                   # long tons -> tonnes
    return dict(name=name, model=spec['model'], csv=out, L=round(L, 3), B=round(B, 3), T=round(T, 3), D=round(1.5 * T, 3),
                Cb_report=cb, Cb_hull=round(h['Cb'], 4),
                LCB_from_AP_report=round(L * (0.5 + spec['lcb_pct'] / 100), 2),
                LCB_from_AP_hull=round(h['LCB_frac'] * h['L'], 2),
                disp_t_report=round(rep_t), disp_t_hull=round(h['V_t']),
                disp_err_pct=round(100 * (h['V_t'] - rep_t) / rep_t, 2),
                area_col_max_err=round(float(np.abs(a_err[:-1]).max()), 4),
                area_col_worst_sta=float(sta[np.abs(a_err[:-1]).argmax()])), a_err, sta


if __name__ == '__main__':
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'hulls')
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for cb, spec in SHIPS.items():
        r, a_err, sta = build(cb, spec, outdir)
        rows.append(r)
        bad = [(s, round(e, 3)) for s, e in zip(sta, a_err) if abs(e) > 0.02]
        print(f"{r['name']}: Cb {r['Cb_hull']} (report {cb}) | disp {r['disp_t_hull']} t vs {r['disp_t_report']} t "
              f"({r['disp_err_pct']}%) | LCB {r['LCB_from_AP_hull']} m vs {r['LCB_from_AP_report']} m | "
              f"area-column max err {r['area_col_max_err']} | stations off by >0.02: {bad}")
    pd.DataFrame(rows).to_csv(os.path.join(outdir, 'series60_catalog.csv'), index=False)
