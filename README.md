# Knot Souls: Procedural Level Generator

Generates a procedural 3D level as a 1-dimensional CW complex: a closed Lissajous-Fourier spine, swept into a tube with a
*closed* Bishop (parallel-transport) frame, with shortcuts (cross-halls, one-way doors) found from the circular distance matrix,
a centroid hub with elevator spokes, smoothed repulsive relaxation to resolve tube overlaps, and Alexander polynomial knot
invariant reporting. Each run numerically checks the statements in the accompanying paper (`Souls_Topology.pdf`).

## Install
Python 3 is required. The file must be named `requirements.txt` (all lowercase).

    pip install -r requirements.txt

## Run

    python3 Souls_Topology.py
    python3 Souls_Topology.py --seed 1 --no-show
    python3 Souls_Topology.py --seed 1 --no-plot
    python3 Souls_Topology.py --seed 1 --html level_3d.html
    python3 Souls_Topology.py --seed 1 --obj level_mesh.obj
    python3 Souls_Topology.py --seed 1 --shortcut-mode budgeted --shortcut-budget 4
    python3 Souls_Topology.py --seed 1 --no-resolve-overlap
    python3 Souls_Topology.py --trials 20 --seed 1

`Results.md` contains the exact output of `python3 Souls_Topology.py --trials 20 --seed 1`.

## Test

    python3 -m unittest -v test_souls_topology.py

## What gets verified on every level (the script asserts the first three)
- `b1 = E - V + C` equals `1 + (number of attached 1-cells)`, and the graph is connected   (Prop. 5.2)
- minimum vertex degree `>= 2`, i.e. no dead ends in the graph                           (Prop. 5.3)
- with spine + spokes only, max walking distance to the hub `<= g/2 + l`                 (Prop. 6.1)
- Bishop holonomy angle `= 2*pi*writhe (mod 2*pi)`; the frame is then closed (reported: error and seam mismatch)
- Alexander polynomial $\Delta(t)$ from a generic planar projection
- fraction of tube samples that overlap a non-neighbouring tube (raw vs. resolved)

## Paper
`Souls_Topology.pdf` (source: `Souls_Topology.tex`, build with `latexmk -pdf Souls_Topology.tex`).
