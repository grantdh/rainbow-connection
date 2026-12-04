"""Real-space valley-Hall domain walls on the FDFD solver of lib/inverse, and their transmission.

Units: a = 1 (lengths in lattice constants); the solver's um are lattice constants here, so k0 = 2 pi (a/lambda).

The plane holds the honeycomb crystal of pwe.py on the lattice R = i a1 + j a2. Each rod takes its radius from
crystal "up" or "down" (one the A<->B swap of the other) according to which side of a wall polyline it lies on.

The wall must cut the same bonds on every segment, or a bend joins two different walls. Projected on the normal of a
zigzag direction, the rods form rows with alternating gaps of 1/3 and 2/3 (in units of the row spacing). The wall
runs in the 1/3 gap, with an A rod on the lower side and a B rod on the upper side:
- horizontal: A_j at j + 1/3 and B_{j+1} at j + 2/3 (lattice coordinate j), so y = (j + 1/2) sqrt3/2;
- 120 degrees: B_c at c - 1/6 and A_c at c + 1/6 (lattice coordinate i + j), so x + y/sqrt3 = c, with A on the
  lower-right side.
Assigning whole cells instead, with a 120-degree line at i + j = c + 1/2, cuts the 2/3 gap on the slanted segment.
A cell centre is a bond midpoint, not a C3 centre of the honeycomb. That Z joined two different walls, and it
blocked the upper half of the gap.

Permittivity: each cell's eps is the area average over a 6 x 6 subgrid. Ez is tangential to every rod surface, so the
arithmetic mean is the correct effective permittivity for this polarization (not a smoothing choice).

Power through a vertical line between columns i and i+1: P ~ sum_j Im(conj(E[i, j]) E[i+1, j]), which is the
x Poynting flux up to a constant for exp(-i w t) (an outgoing e^{ikx} gives +k). Only ratios are used.
"""
from __future__ import annotations

import multiprocessing as mp
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lib" / "inverse"))
from fdfd import Grid, Laplacian, Solution  # noqa: E402

from pwe import A1, A2, SQ3, TAU_A, TAU_B, Crystal  # noqa: E402

ROW = SQ3 / 2  # spacing of zigzag lattice lines


@dataclass(frozen=True)
class Layout:
    """Domain and wall geometry in units of a."""
    width: float = 22.0        # inside the PML
    height: float = 16.0
    pml: float = 5.0           # slow edge modes near the band edges reflect off thinner PMLs (README)
    dx: float = 1 / 20
    j_low: int = -4            # lower wall on the midline between rows j_low and j_low + 1
    rise: int = 6              # the Z's slanted segment climbs this many rows (length = rise, in a)
    x_bend: float = 3.0        # x of the lower bend, approximately (domain centred on 0)
    x_src: float = -8.0        # source line, on the lower segment
    x_ref: float = -3.0        # reflection line, between the source and the first bend
    x_out: float = 8.0         # output flux line, on the upper segment
    src_half: float = 2.0      # half-height of the line source

    @property
    def y_src(self) -> float:
        return _midline_y(self.j_low)


def _midline_y(j: int) -> float:
    return (j + 0.5) * ROW


def wall(kind: str, L: Layout) -> list[tuple[float, float, float, float]]:
    """The wall as line pieces (x0, x1, y(x0), y(x1)), x0 < x1, extended past the domain on both ends.
    kind: "straight" (horizontal on the lower midline), "z" (two 120-degree bends), or "none"."""
    far = 1e3
    yA = L.y_src
    if kind == "none":
        return []
    if kind == "straight":
        return [(-far, far, yA, yA)]
    if kind != "z":
        raise ValueError(kind)
    yB = _midline_y(L.j_low + L.rise)
    # 120-degree family: the line i + j = c, i.e. x + y/sqrt3 = c (see the module docstring)
    c = np.floor(L.x_bend + yA / SQ3)
    u = lambda y: c - y / SQ3  # noqa: E731  x on that line at height y
    xv1, xv2 = u(yA), u(yB)          # lower and upper bend; xv2 = xv1 - rise/2
    return [(-far, xv1, yA, yA), (xv2, xv1, yB, yA), (xv2, far, yB, yB)]


def below(x: float, y: float, pieces) -> bool:
    """Parity of upward-ray crossings: odd means the point is below the wall (wall pieces run to +-infinity)."""
    n = 0
    for x0, x1, y0, y1 in pieces:
        if x0 <= x < x1:
            n += y0 + (y1 - y0) * (x - x0) / (x1 - x0) > y
    return bool(n % 2)


def _seg_distance(x: float, y: float, piece) -> float:
    x0, x1, y0, y1 = piece
    p0, p1 = np.array([x0, y0]), np.array([x1, y1])
    t = np.clip(np.dot([x, y] - p0, p1 - p0) / np.dot(p1 - p0, p1 - p0), 0, 1)
    return float(np.linalg.norm([x, y] - (p0 + t * (p1 - p0))))


def distance(x: float, y: float, pieces) -> float:
    return min((_seg_distance(x, y, q) for q in pieces), default=np.inf)


def grid(L: Layout) -> tuple[Grid, tuple[float, float]]:
    """The FDFD grid and the physical coordinate of its lower-left corner (domain centred on 0)."""
    npml = int(round(L.pml / L.dx))
    nx, ny = int(round(L.width / L.dx)) + 2 * npml, int(round(L.height / L.dx)) + 2 * npml
    return Grid(nx, ny, L.dx, npml), (-nx * L.dx / 2, -ny * L.dx / 2)


def rods(up: Crystal, down: Crystal, kind: str, L: Layout) -> list[tuple[float, float, float]]:
    """(x, y, r) of every rod covering the grid, PML included: crystal `up` above the wall, `down` below it."""
    _, (x0, y0) = grid(L)
    hx, hy = -x0 + 1, -y0 + 1
    pieces = wall(kind, L)
    jmax = int(hy / ROW) + 2
    imax = int(hx) + jmax + 2
    out = []
    for j in range(-jmax, jmax + 1):
        for i in range(-imax, imax + 1):
            R = i * A1 + j * A2
            if abs(R[0]) > hx or abs(R[1]) > hy:
                continue
            for tau, which in ((TAU_A, "rA"), (TAU_B, "rB")):
                x, y = R + tau
                out.append((x, y, getattr(down if below(x, y, pieces) else up, which)))
    return out


def line_defect(crystal: Crystal, kind: str, L: Layout, dmax: float = 0.8) -> list[tuple[float, float, float]]:
    """The trivial control: `crystal` everywhere, minus the row of rods just below the wall path (the nearest rods
    sit 0.14 a from it, the next 0.72 a), which leaves a line-defect guide along the same path."""
    pieces = wall(kind, L)
    return [(x, y, r) for x, y, r in rods(crystal, crystal, "none", L)
            if not (below(x, y, pieces) and distance(x, y, pieces) < dmax)]


def wall_contacts(rod_list, kind: str, L: Layout, corner: float = 1.0) -> dict:
    """For each wall piece and side, the distance and radii of the rods nearest to it inside the domain, away from
    the corners. A wall of one type has the same (distance, radius) on every piece."""
    pieces = wall(kind, L)
    corners = [(x0, y0) for x0, x1, y0, y1 in pieces if abs(x0) < L.width] + \
              [(x1, y1) for x0, x1, y0, y1 in pieces if abs(x1) < L.width]
    best: dict = {}
    for x, y, r in rod_list:
        if abs(x) > L.width / 2 or abs(y) > L.height / 2 or any(np.hypot(x - a, y - b) < corner for a, b in corners):
            continue
        d = [_seg_distance(x, y, q) for q in pieces]
        k = int(np.argmin(d))
        key = (k, "down" if below(x, y, pieces) else "up")
        dk = round(d[k], 3)
        if key not in best or dk < best[key][0]:
            best[key] = (dk, {r})
        elif dk == best[key][0]:
            best[key][1].add(r)
    return best


def permittivity(rod_list, crystal: Crystal, L: Layout, sub: int = 6) -> np.ndarray:
    """Cell-averaged eps on the grid (cell i covers [x0 + i dx, x0 + (i+1) dx))."""
    g, (x0, y0) = grid(L)
    dx = L.dx
    offs = (np.arange(sub) + 0.5) / sub * dx
    fill = np.zeros((g.nx, g.ny))
    for cx, cy, r in rod_list:
        ia, ib = max(0, int((cx - r - x0) / dx)), min(g.nx, int((cx + r - x0) / dx) + 1)
        ja, jb = max(0, int((cy - r - y0) / dx)), min(g.ny, int((cy + r - y0) / dx) + 1)
        if ia >= ib or ja >= jb:
            continue
        X = x0 + np.arange(ia, ib)[:, None, None, None] * dx + offs[None, None, :, None]
        Y = y0 + np.arange(ja, jb)[None, :, None, None] * dx + offs[None, None, None, :]
        inside = ((X - cx) ** 2 + (Y - cy) ** 2 < r * r).mean(axis=(2, 3))
        fill[ia:ib, ja:jb] = np.maximum(fill[ia:ib, ja:jb], inside)
    return crystal.eps_bg + (crystal.eps_rod - crystal.eps_bg) * fill


def flux_x(E: np.ndarray, i: int, ja: int, jb: int) -> float:
    return float(np.sum(np.imag(np.conj(E[i, ja:jb]) * E[i + 1, ja:jb])))


_CASES: dict = {}  # name -> eps, set before the pool forks so workers inherit it instead of receiving copies


def _solve_one(job):
    name, k, f, L, keep = job
    g, (x0, y0) = grid(L)
    col = lambda x: int(round((x - x0) / g.dx))  # noqa: E731
    row = lambda y: int(round((y - y0) / g.dx))  # noqa: E731
    b = np.zeros((g.nx, g.ny), dtype=complex)
    b[col(L.x_src), row(L.y_src - L.src_half):row(L.y_src + L.src_half)] = 1.0
    E = Solution(Laplacian(g, 1.0 / f), _CASES[name]).solve(b.ravel()).reshape(g.nx, g.ny)
    ja, jb = g.npml, g.ny - g.npml
    return name, k, flux_x(E, col(L.x_out), ja, jb), flux_x(E, col(L.x_ref), ja, jb), (E if keep else None)


def sweep(cases: dict[str, np.ndarray], L: Layout, freqs, keep: dict[str, int] | None = None, workers: int = 6):
    """Every (case, frequency) solve through one pool of single-threaded workers (6 workers x 12 BLAS threads
    oversubscribed the cores 2x). Returns, per case, P_out and P_ref (flux through the output and reflection lines,
    for a line current of half-height L.src_half on the source line) and the field at keep[case] (a frequency index)."""
    global _CASES
    _CASES = cases
    keep = keep or {}
    jobs = [(name, k, float(f), L, keep.get(name) == k) for name in cases for k, f in enumerate(freqs)]
    P_out = {n: np.zeros(len(freqs)) for n in cases}
    P_ref = {n: np.zeros(len(freqs)) for n in cases}
    fields = {}
    with mp.get_context("fork").Pool(workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        for name, k, po, pr, E in pool.imap_unordered(_solve_one, jobs):
            P_out[name][k], P_ref[name][k] = po, pr
            if E is not None:
                fields[name] = E
    return P_out, P_ref, fields
