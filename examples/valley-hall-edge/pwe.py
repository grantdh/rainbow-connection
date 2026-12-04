"""Plane-wave bands and Berry curvature of a 2D honeycomb photonic crystal, Ez (TM) polarization.

Triangular Bravais lattice, a = 1:  a1 = (1, 0), a2 = (1/2, sqrt3/2);  b1 = 2pi (1, -1/sqrt3), b2 = 2pi (0, 2/sqrt3).
Two rods per cell, at tau_A = (0, +1/(2 sqrt3)) and tau_B = (0, -1/(2 sqrt3)) (bond length 1/sqrt3).
K = (2 b1 + b2)/3 = (4pi/3, 0), K' = -K, M = b2/2.

Ez obeys  -lap Ez = (w/c)^2 eps Ez.  With Ez = sum_G E_G e^{i(k+G).r}:
    |k+G|^2 E_G = (w/c)^2 sum_G' eps(G - G') E_G'
a generalized Hermitian problem whose right-hand matrix is the exact Fourier convolution of eps > 0, hence positive
definite. Rod form factor: eps(G) = eps_b delta_G0 + (eps_r - eps_b) sum_j f_j 2 J1(|G| r_j)/(|G| r_j) e^{-i G.tau_j}.

Berry curvature: Fukui-Hatsugai-Suzuki (J. Phys. Soc. Jpn. 74, 1674 (2005)) on an N x N grid of the reciprocal cell,
with links U = <u_k| eps |u_k'>/|.| (the eps inner product makes the generalized eigenvectors orthonormal). The cell is
closed into a torus by the periodic gauge u_{k+b}(G) = u_k(G + b), so the total Chern number is an integer by
construction and the valley Chern numbers are sums over the two triangles s > t (K) and s < t (K') of the cell.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import eigh
from scipy.special import j1

SQ3 = np.sqrt(3.0)
A1, A2 = np.array([1.0, 0.0]), np.array([0.5, SQ3 / 2])
B1, B2 = 2 * np.pi * np.array([1.0, -1 / SQ3]), 2 * np.pi * np.array([0.0, 2 / SQ3])
TAU_A, TAU_B = np.array([0.0, 1 / (2 * SQ3)]), np.array([0.0, -1 / (2 * SQ3)])
CELL_AREA = SQ3 / 2
K_PT, M_PT, G_PT = (2 * B1 + B2) / 3, B2 / 2, np.zeros(2)


@dataclass(frozen=True)
class Crystal:
    rA: float          # rod radii in units of a
    rB: float
    eps_rod: float = 3.48 ** 2
    eps_bg: float = 1.0

    def swapped(self) -> "Crystal":
        return replace(self, rA=self.rB, rB=self.rA)


class PWE:
    def __init__(self, crystal: Crystal, gmax: float = 7.0):
        """Plane waves |k+G| < gmax * 2pi (k-dependent, so every point group operation that fixes k maps the basis
        onto itself and the K-point degeneracy is exact). They are drawn from one master set |G| < (gmax + 1.2) 2pi,
        and eigenvectors are returned on the master set (zeros outside the basis), so overlaps between any two k and
        the shift u(G + b) are plain index operations."""
        self.c = crystal
        self.cut = gmax * 2 * np.pi
        n = int(np.ceil((gmax + 1.2) * 1.5)) + 1
        m, p = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij")
        G = m[..., None] * B1 + p[..., None] * B2
        keep = np.linalg.norm(G, axis=-1) < (gmax + 1.2) * 2 * np.pi
        self.mn = np.stack([m[keep], p[keep]], axis=1)
        self.G = G[keep]
        self.index = {tuple(v): i for i, v in enumerate(self.mn)}
        self._perm: dict = {}
        dG = self.G[:, None, :] - self.G[None, :, :]
        self.B = self._eps_ft(dG)

    def _eps_ft(self, G: np.ndarray) -> np.ndarray:
        c = self.c
        g = np.linalg.norm(G, axis=-1)
        out = np.zeros(g.shape, dtype=complex)
        for r, tau in ((c.rA, TAU_A), (c.rB, TAU_B)):
            f = np.pi * r * r / CELL_AREA
            x = np.maximum(g * r, 1e-12)
            form = np.where(x > 1e-12, 2 * j1(x) / x, 1.0)
            out += (c.eps_rod - c.eps_bg) * f * form * np.exp(-1j * (G @ tau))
        out[g < 1e-12] += c.eps_bg
        return out

    def solve(self, k: np.ndarray, nbands: int) -> tuple[np.ndarray, np.ndarray]:
        """Normalized frequencies a/lambda (= w a / 2 pi c) and eps-orthonormal eigenvectors (columns, master set)."""
        q = np.linalg.norm(k + self.G, axis=1)
        sel = np.flatnonzero(q < self.cut)
        w2, vs = eigh(np.diag(q[sel] ** 2), self.B[np.ix_(sel, sel)], subset_by_index=[0, nbands - 1])
        v = np.zeros((len(self.G), nbands), dtype=complex)
        v[sel] = vs
        return np.sqrt(np.maximum(w2, 0)) / (2 * np.pi), v

    def bands(self, path: np.ndarray, nbands: int) -> np.ndarray:
        return np.array([self.solve(k, nbands)[0] for k in path])

    def shifted(self, v: np.ndarray, dm: int, dn: int) -> np.ndarray:
        """Coefficients of the same Bloch state relabelled at k + dm b1 + dn b2: u'(G) = u(G + dm b1 + dn b2).
        v holds coefficients on its last axis."""
        key = (dm, dn)
        if key not in self._perm:
            j = np.array([self.index.get((m + dm, n + dn), -1) for m, n in self.mn])
            self._perm[key] = (np.flatnonzero(j >= 0), j[j >= 0])
        dst, src = self._perm[key]
        out = np.zeros_like(v)
        out[..., dst] = v[..., src]
        return out

    def berry(self, band: int, N: int = 36) -> dict:
        """Plaquette Berry phases F[i, j] on the reduced grid k = (i b1 + j b2)/N; total and valley Chern numbers,
        and the plaquette centres k_c[i, j] (for plotting F)."""
        u = np.empty((N, N, len(self.G)), dtype=complex)
        for i in range(N):
            for j in range(N):
                u[i, j] = self.solve((i * B1 + j * B2) / N, band + 1)[1][:, band]
        Bu = u @ self.B.T  # (eps u) per k, for the eps inner product <a|eps|b> = conj(a) . (B b)
        # neighbours along b1 and b2; across the cell edge the same Bloch state in the periodic gauge u(G + b)
        B1u, B2u = np.roll(Bu, -1, axis=0), np.roll(Bu, -1, axis=1)
        B1u[-1] = self.shifted(Bu[0], 1, 0)
        B2u[:, -1] = self.shifted(Bu[:, 0], 0, 1)
        U1, U2 = (np.einsum("ijg,ijg->ij", u.conj(), nb) for nb in (B1u, B2u))
        U1, U2 = U1 / np.abs(U1), U2 / np.abs(U2)
        F = np.angle(U1 * np.roll(U2, -1, axis=0) / np.roll(U1, -1, axis=1) / U2)
        s, t = np.meshgrid((np.arange(N) + 0.5) / N, (np.arange(N) + 0.5) / N, indexing="ij")
        K_side = s > t
        return dict(F=F, C=F.sum() / (2 * np.pi), C_K=F[K_side].sum() / (2 * np.pi),
                    C_Kp=F[~K_side].sum() / (2 * np.pi), k_c=s[..., None] * B1 + t[..., None] * B2)


def kpath(n: int = 30) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str]]]:
    """Gamma -> M -> K -> Gamma; returns points, arc length and tick labels."""
    corners = [G_PT, M_PT, K_PT, G_PT]
    pts, x, ticks, s = [], [], [(0.0, "Γ")], 0.0
    for a, b, lab in zip(corners[:-1], corners[1:], ["M", "K", "Γ"]):
        L = np.linalg.norm(b - a)
        m = max(2, int(round(n * L / np.linalg.norm(K_PT))))
        for t in np.linspace(0, 1, m, endpoint=False):
            pts.append(a + t * (b - a)); x.append(s + t * L)
        s += L
        ticks.append((s, lab))
    pts.append(corners[-1]); x.append(s)
    return np.array(pts), np.array(x), ticks
