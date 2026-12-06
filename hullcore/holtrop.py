"""Holtrop-Mennen (1982/1984) calm-water resistance, vectorised with numpy.

Reference: J. Holtrop, G.G.J. Mennen, An approximate power prediction method,
International Shipbuilding Progress 29 (1982) 166-170, and J. Holtrop, A statistical
re-analysis of resistance and propulsion data, International Shipbuilding Progress 31 (1984) 272-276.

All inputs in SI units (m, m^2, m^3, m/s). Returns forces in N.
lcb = longitudinal centre of buoyancy forward of 0.5 L, in percent of L (negative = aft).
"""
import numpy as np

RHO_SW = 1025.0        # kg/m^3
NU_SW = 1.1883e-6      # m^2/s, sea water 15 degC
G0 = 9.81

# validity range of the regression (Holtrop 1984, cargo/general ships), used only to flag results
RANGE = dict(Fn=(0.0, 0.45), Cp=(0.55, 0.85), LB=(3.9, 14.9), BT=(2.1, 4.0))


def holtrop(L, B, T, vol, Cp, Cm, Cwp, lcb, S, V, Cb=None, Abt=0.0, hB=0.0, At=0.0, Cstern=0.0,
            S_app=0.0, k2=1.5, iE=None, rho=RHO_SW, nu=NU_SW, g=G0):
    L, B, T, vol, Cp, Cm, Cwp, lcb, S, V = map(lambda a: np.asarray(a, float),
                                               (L, B, T, vol, Cp, Cm, Cwp, lcb, S, V))
    TF = T
    Fn = V / np.sqrt(g * L)
    q = 0.5 * rho * V ** 2

    # friction (ITTC-57) and form factor
    Rn = V * L / nu
    CF = 0.075 / (np.log10(Rn) - 2.0) ** 2
    RF = q * S * CF
    LR = L * (1 - Cp + 0.06 * Cp * lcb / (4 * Cp - 1))
    c14 = 1 + 0.011 * Cstern
    one_k1 = 0.93 + 0.487118 * c14 * (B / L) ** 1.06806 * (T / L) ** 0.46106 * (L / LR) ** 0.121563 \
        * (L ** 3 / vol) ** 0.36486 * (1 - Cp) ** -0.604247
    R_app = q * S_app * k2 * CF

    # wave resistance (Fn < 0.4 branch)
    BL = B / L
    c7 = np.where(BL < 0.11, 0.229577 * BL ** 0.33333, np.where(BL <= 0.25, BL, 0.5 - 0.0625 * L / B))
    if iE is None:
        iE = 1 + 89 * np.exp(-(L / B) ** 0.80856 * (1 - Cwp) ** 0.30484 * (1 - Cp - 0.0225 * lcb) ** 0.6367
                             * (LR / B) ** 0.34574 * (100 * vol / L ** 3) ** 0.16302)
    c1 = 2223105 * c7 ** 3.78613 * (T / B) ** 1.07961 * (90 - iE) ** -1.37565
    c3 = 0.56 * Abt ** 1.5 / (B * T * (0.31 * np.sqrt(Abt) + TF - hB)) if Abt > 0 else 0.0 * L
    c2 = np.exp(-1.89 * np.sqrt(c3))
    c5 = 1 - 0.8 * At / (B * T * Cm)
    lam = np.where(L / B < 12, 1.446 * Cp - 0.03 * L / B, 1.446 * Cp - 0.36)
    c16 = np.where(Cp < 0.8, 8.07981 * Cp - 13.8673 * Cp ** 2 + 6.984388 * Cp ** 3, 1.73014 - 0.7067 * Cp)
    m1 = 0.0140407 * L / T - 1.75254 * vol ** (1 / 3) / L - 4.79323 * B / L - c16
    L3V = L ** 3 / vol
    c15 = np.where(L3V < 512, -1.69385,
                   np.where(L3V <= 1726.91, -1.69385 + (L / vol ** (1 / 3) - 8.0) / 2.36, 0.0))
    m2 = c15 * Cp ** 2 * np.exp(-0.1 * Fn ** -2)
    RW = c1 * c2 * c5 * vol * rho * g * np.exp(m1 * Fn ** -0.9 + m2 * np.cos(lam * Fn ** -2))

    # bulb and transom (zero for Abt = At = 0)
    if Abt > 0:
        PB = 0.56 * np.sqrt(Abt) / (TF - 1.5 * hB)
        Fni = V / np.sqrt(g * (TF - hB - 0.25 * np.sqrt(Abt)) + 0.15 * V ** 2)
        RB = 0.11 * np.exp(-3 * PB ** -2) * Fni ** 3 * Abt ** 1.5 * rho * g / (1 + Fni ** 2)
    else:
        RB = 0.0 * L
    if At > 0:
        FnT = V / np.sqrt(2 * g * At / (B + B * Cwp))
        c6 = np.where(FnT < 5, 0.2 * (1 - 0.2 * FnT), 0.0)
        RTR = q * At * c6
    else:
        RTR = 0.0 * L

    # model-ship correlation
    c4 = np.minimum(TF / L, 0.04)
    if Cb is None:
        Cb = Cp * Cm
    CA = 0.006 * (L + 100) ** -0.16 - 0.00205 + 0.003 * np.sqrt(L / 7.5) * np.asarray(Cb) ** 4 * c2 * (0.04 - c4)
    RA = q * S * CA

    RT = RF * one_k1 + R_app + RW + RB + RTR + RA
    flag = ((Fn > RANGE['Fn'][1]) | (Cp < RANGE['Cp'][0]) | (Cp > RANGE['Cp'][1]) | (L / B < RANGE['LB'][0])
            | (L / B > RANGE['LB'][1]) | (B / T < RANGE['BT'][0]) | (B / T > RANGE['BT'][1]))
    return dict(RT=RT, RF=RF, one_k1=one_k1, RW=RW, RA=RA, RB=RB, RTR=RTR, R_app=R_app, CF=CF, CA=CA, iE=iE,
                Fn=Fn, CT=RT / (q * S), out_of_range=flag)


if __name__ == '__main__':
    # worked example of Holtrop & Mennen (1982): published RF = 869.63 kN, RW = 557.11 kN, R_app = 8.83 kN,
    # total about 1793 kN at 25 kn. RF, RW, R_app and RB are reproduced; the total differs by about 1%
    # through the stern-shape term c14 (Cstern = 10 here; the default is Cstern = 0, so c14 = 1).
    r = holtrop(L=205.0, B=32.0, T=10.0, vol=37500.0, Cp=0.5833, Cm=0.98, Cwp=0.75, lcb=-0.75, S=7381.45,
                V=25 * 0.5144, Abt=20.0, hB=4.0, At=16.0, Cstern=10.0, S_app=50.0, k2=1.5, iE=12.08)
    print({k: (float(v) / 1e3 if k in ('RT', 'RF', 'RW', 'RA', 'RB', 'RTR', 'R_app') else float(v))
           for k, v in r.items()})
