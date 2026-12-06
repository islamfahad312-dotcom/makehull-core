"""Read a half hull stored as stations x 21 points."""
import numpy as np
import pandas as pd

P = 21                                   # points per station


def load_hull(path):
    df = pd.read_csv(path, header=None)
    a = df.iloc[6:, 3:6].apply(pd.to_numeric, errors='coerce').dropna().values
    a = a.astype(np.float32)
    assert len(a) % P == 0, f"{path}: {len(a)} points is not a multiple of {P}"
    H = a.reshape(-1, P, 3)
    spread = np.ptp(H[:, :, 0], axis=1)
    if spread.max() > 2.0:
        print(f"  [warn] {path}: x varies by {spread.max():.1f} m inside a block -> "
              f"check that points are listed station by station")
    H[:, :, 0] = H[:, :, 0].mean(1, keepdims=True)
    H = H[np.argsort(H[:, 0, 0])]
    for s in range(len(H)):
        z = np.round(H[s, :, 2], 5)         # snap ~1e-15 float noise: flat-bottom points tie
        z[np.abs(z) < 1e-6] = 0.0           # on z and are then ordered by y (not by noise)
        o = np.lexsort((H[s, :, 1], z))
        H[s] = H[s][o]
        H[s, :, 2] = z[o]
    return H
