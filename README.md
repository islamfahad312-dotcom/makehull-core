# MakeHull: GNN-CVAE for ship hull generation

MakeHull generates ship hulls with a graph-based conditional variational autoencoder (GNN-CVAE). The hull is a graph
of 20 stations × 21 points. The model takes the main requirements (length, breadth, draft, displacement and LCB) and
produces new hull shapes that meet them.

This repository, `makehull-core`, is the public part of the project: the hull graph and message-passing layers used in
the GNN-CVAE, plus the hydrostatics, resistance and data code around it. The full generative model will stay private
until the paper is published.

![Series 60 body plan and resistance curves](docs/series60.png)

## What is here

| Module | What it does |
|---|---|
| `hullcore/graph.py` | The GNN part: a hull as a graph of stations × points, and the message-passing stack conditioned with FiLM |
| `hullcore/hydrostatics.py` | Displacement, LCB, Cb, Cp, Cm, Cwp and wetted surface for a batch of hulls; differentiable, so it can sit inside a loss |
| `hullcore/holtrop.py` | Holtrop–Mennen calm-water resistance, vectorised |
| `hullcore/offsets.py` | Converts any station offset table to a regular 20 × 21 point grid |
| `data/series60/` | The five Series 60 parent hulls (Cb 0.60 to 0.80), rebuilt from the published offset tables |

## What is not here

The hull generator, the constrained decoder, the full CVAE, the training code and the trained weights are not
public, because the paper is not published yet. This repository does not generate hulls on its own.

## Quick start

```bash
git clone https://github.com/islamfahad312-dotcom/makehull-core.git
cd makehull-core
pip install -r requirements.txt
python examples/series60_report.py     # prints the table, draws the figure above
python -m pytest                       # runs the checks below
```

```python
import torch
from hullcore import load_hull, hydro

hull = torch.tensor(load_hull("data/series60/S60_Cb070.csv")).unsqueeze(0)   # (1, 20, 21, 3)
h = hydro(hull, T=torch.tensor([10.452]))
print(h["V"], h["Cb"], h["LCB"])       # displacement (t), block coefficient, LCB from the aft end (m)
```

## Checks

- A box barge gives the hand-calculated displacement, LCB, coefficients and wetted surface.
- All five Series 60 hulls match the published displacement within 1%.
- The resistance code reproduces the friction and wave terms of the Holtrop and Mennen (1982) worked example
  within 0.5%, and the total within 1.5%.

`python data/source/build_series60.py` rebuilds the hulls from the transcribed tables and compares section areas
with the area column in those tables. Two entries disagree by more than 0.02: Cb 0.75 at station 4 and Cb 0.80 at
station 20. That column is only used for checking, so it does not change the hulls.

## References

- F. H. Todd, *Series 60: Methodical experiments with models of single-screw merchant ships*, DTMB Report 1712, 1963.
- J. Holtrop, G. G. J. Mennen, *An approximate power prediction method*, International Shipbuilding Progress 29, 1982.
- J. Holtrop, *A statistical re-analysis of resistance and propulsion data*, International Shipbuilding Progress 31, 1984.

## License

MIT, for the code in this repository.
