# Valley-Hall edge states: a bulk topological invariant, then light around sharp corners

The question this example answers: does a valley Chern number computed from the bulk bands of a photonic
crystal predict an edge mode that turns sharp corners without reflecting, and do two independent solvers agree
on how well it does?

```
pwe.py        plane-wave bands of a honeycomb of Si rods (Ez), Berry curvature by Fukui-Hatsugai-Suzuki
                 -> Dirac point, gap, total and valley Chern numbers, C_K -> 1/2 as the gap closes
edge.py       real-space domain walls on lib/inverse's FDFD solver
                 -> bulk, straight wall, Z-shaped wall (two 120-degree corners), trivial line-defect control
meep_edge.py  MEEP 2D, same rods as cylinders, broadband flux
                 -> Z / straight against FDFD
run.py        the driver: gated checks, results/RESULTS.md, results/summary.json, results/valley_hall.png
```

```bash
~/miniconda3_arm64/envs/meep_arm/bin/python run.py                   # ~4 min (FDFD 1-2 min, MEEP 2 min)
~/miniconda3_arm64/envs/meep_arm/bin/python run.py --skip-meep       # ~1.5 min
~/miniconda3_arm64/envs/meep_arm/bin/python run.py --skip-transport  # bands and topology, ~10 s
```

The MEEP runs go through `exlib.run`, which queues them behind other sessions' work on the exclusive
`machlock bench` lock. On a shared machine, run with `MUPPET_SHARE=1` (no gate here depends on wall time).

## The structure

A triangular lattice (a = 1) with two Si rods per cell (eps = 3.48², in air), Ez polarization. With equal rods
(r = 0.16 a) the first two bands touch at K in a Dirac cone protected by C3v. Crystal I has rA = 0.19 a and
rB = 0.13 a. That breaks inversion and opens a gap between a/λ 0.2804 and 0.3367 (18 %). Crystal II is I with
A and B swapped, which is the inversion image of I. For a 1550 nm midgap, a = 478 nm with rods of 91 and 62 nm
radius.

The Berry curvature of band 1 piles up at the two valleys with opposite signs. Its integral over the half of the
Brillouin zone around K, the valley Chern number C_K, is −0.153 for crystal I and +0.153 for crystal II. A wall
between I and II therefore carries a jump in C_K and binds an edge mode in each valley, propagating in opposite
directions. A 120-degree corner maps the wall onto itself by C3 and keeps the valley, so the mode has no
same-valley partner to reflect into.

## Checks (2026-12-04, M2 Max)

| check | result |
|---|---|
| Dirac point at K with rA = rB | bands 1-2 at 0.307636, split 0 (gate 1e-10) |
| plane-wave convergence, 187 -> 349 plane waves | 2.2e-4 at K and M (gate 3e-4) |
| bands of I and II | identical to 0 (gate 1e-10) |
| total Chern number of band 1, I and II | 0.0 (gate 1e-9) |
| C_K + C_K′, and C_K(I) + C_K(II) | 0 (gates 1e-9, 1e-6); C_K(I) = −0.1533 |
| \|C_K\| as the rod difference shrinks 0.06 -> 0.00375 | 0.053, 0.153, 0.281, 0.381, 0.439, monotone |
| Richardson (O(d²)) on the three smallest | 0.5026 (gate 1/2 ± 0.01) |
| one wall type on every segment, straight and Z | nearest rods 0.144 a, r = 0.13, on all 8 segment sides |
| bulk crystal at a/λ 0.292-0.326 | 4.9e-10 of the wall's power (gate 1e-6) |
| valley wall through the Z, 13 frequencies | T = 0.932-1.018 (mean 0.979), R = −0.015-0.068 (gate T > 0.9) |
| energy balance through the Z | max \|T + R − 1\| 0.003 (gate 0.03) |
| Z / straight, MEEP 20 px/a vs FDFD | MEEP 0.941-1.015, max \|ΔT\| 0.038 (gate 0.05) |
| reported: line-defect guide, same Z | T = 0.577-1.029 (mean 0.837), R = −0.030-0.421 |
| reported: valley Chern jump across the wall | 0.307 |

15 gated checks pass, 0 fail, 4 reported, 227 s.

## Readings

- **Half-integer only in the limit.** |C_K| = 1/2 belongs to a massive Dirac cone whose curvature lies wholly
  inside the half zone. An 18 % gap spreads the curvature, and the triangle boundary cuts off some of it, so the
  design has 0.153. Shrinking the rod difference by halves gives 0.281, 0.381, 0.439: 1/2 − |C_K| falls by less
  than half at each step, so the approach is not linear in the mass. Richardson extrapolation on the last three
  points, assuming an O(d²) error, gives 0.5026. The total Chern number is exactly 0, as time reversal requires. The
  integers are in the limit and in the sum, not in C_K itself.
- **Robustness is broadband, not perfect.** Across the inner 60 % of the gap the valley wall passes 0.93-1.02 of
  the straight wall's power through two sharp corners. The line defect sometimes does as well, but it drops to 0.58
  around a/λ 0.295 and 0.297. Its 120-degree bends are good at some frequencies and poor at others. The valley wall
  has no such holes.
- **The ratio is a true transmission.** The upstream structure and the source are identical, so the incident wave
  is the same in both runs. A reflection line between the source and the first bend gives R = 1 − P_ref(Z)/P_ref
  (straight), and T + R = 1 to 0.003, so the Z loses nothing to radiation: what does not pass is reflected. Values
  of T above 1 (at most 1.018) measure the edge mode's PML reflection. With 2.5, 4 and
  5.5 a PMLs the middle of the band moved by about 2 %, and the band edges by up to 15 %. That is why the gates use
  the inner 60 % of the gap and a 5 a PML.
- **Wall geometry matters.** A wall must cut the same bonds on every segment. The first version assigned whole
  cells to a side. A cell centre is a bond midpoint, not a C3 centre of the honeycomb. As a result its slanted
  segment was the other wall type, and the Z blocked every frequency above a/λ 0.305. edge.py now assigns each rod
  by its own position, and every segment has small rods facing each other 0.144 a from the wall.
- **Wall type.** Of the two zigzag walls between I and II, the small-small one ("I up") carries power across the
  whole gap. The big-big one ("II up") cuts off above a/λ ≈ 0.31.

## Limits

- 2D: infinitely tall rods. A slab version (holes in a Si membrane, TE-like modes) needs 3D and a light-cone check.
- Not measured: edge-mode dispersion (a supercell eigenproblem) and disorder statistics.
- Each FDFD solve is a 333k-unknown SuperLU factorization (640 x 520 cells at a/20, 5 a PML) with the MMD ordering
  (`fdfd.lu`; COLAMD is 2.6x slower). The 65 solves take 1-2 min (67-99 s measured on a shared machine) in one pool of six single-threaded workers.
