#!/usr/bin/env python
"""Valley-Hall topological edge states: bulk invariants -> robust transport around sharp bends -> MEEP check.

A honeycomb of Si rods (eps = 3.48^2) in air, Ez polarization. With equal rods (r = 0.16 a) bands 1 and 2 touch at
K in a Dirac cone. Making the two rods unequal (rA = 0.19 a, rB = 0.13 a, crystal I; swapped, crystal II) breaks
inversion and opens a gap. Each valley then carries Berry flux of opposite sign in I and II. A wall between I and II
binds one edge mode per valley, and since a 120-degree bend preserves the valley, light turns sharp corners with
little backscattering. A trivial line-defect guide with the same bends has no such protection.

1. Bands (pwe.py): exact Dirac degeneracy at K, convergence, identical bands of I and II, the gap.
2. Topology (pwe.py, Fukui-Hatsugai-Suzuki): total Chern number 0, valley Chern numbers +-C_K that flip sign under
   A <-> B, and C_K -> 1/2 as the gap closes (Richardson extrapolation in the rod difference).
3. Transport (edge.py, FDFD of lib/inverse): every wall segment of one type; bulk transmission in the gap; T and R of
   the Z-shaped wall against the straight one; the line-defect control along the same Z; the field map at midgap.
4. MEEP 2D (meep_edge.py through exlib.run): the same straight and Z walls in the time domain, with MEEP's own
   cylinder averaging; its Z / straight ratio is compared with FDFD's.

Units: a = 1, frequencies are a/lambda. For a midgap wavelength of 1550 nm, a = 1550 nm x (a/lambda)_mid.

Run:  ~/miniconda3_arm64/envs/meep_arm/bin/python run.py [--skip-meep] [--skip-transport] [--meep-res 20]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
import exlib  # noqa: E402
import edge  # noqa: E402
import pwe  # noqa: E402

RES = HERE / "results"
R0, DR = 0.16, 0.03                     # design: rA = R0 + DR, rB = R0 - DR
CRYSTAL_I = pwe.Crystal(R0 + DR, R0 - DR)
CRYSTAL_II = CRYSTAL_I.swapped()
DR_SERIES = [0.06, DR, 0.015, 0.0075, 0.00375]  # rod differences for the C_K -> 1/2 limit (each half the last)
GMAX, GMAX_FINE = 7.0, 10.0
N_BERRY = 24
N_FREQ = 13
ENERGY_TOL = 0.03
MEEP_TOL = 0.05


def stage(t):
    print(f"\n=== {t} ===", flush=True)


def bands_stage(checks: exlib.Checks, S: dict) -> dict:
    stage("1. Bands (plane waves)")
    w, _ = pwe.PWE(pwe.Crystal(R0, R0), GMAX).solve(pwe.K_PT, 3)
    split = (w[1] - w[0]) / w[0]
    checks.add("Dirac point at K, rA = rB", split < 1e-10, f"bands 1-2 at {w[0]:.6f}, split {split:.1e}",
               "< 1e-10 (C3v at K: exact degeneracy in a k-dependent basis)")
    p7, p10 = pwe.PWE(CRYSTAL_I, GMAX), pwe.PWE(CRYSTAL_I, GMAX_FINE)
    conv = 0.0
    for k in (pwe.K_PT, pwe.M_PT):
        w10 = p10.solve(k, 2)[0]
        conv = max(conv, abs(p7.solve(k, 2)[0] - w10).max() / w10.min())
    checks.add("plane-wave convergence", conv < 3e-4, f"max rel change {conv:.1e} at K, M (|k+G| < {GMAX:g} -> {GMAX_FINE:g} x 2pi)",
               "< 3e-4")
    pts, x, ticks = pwe.kpath(40)
    bI, bII = p7.bands(pts, 4), pwe.PWE(CRYSTAL_II, GMAX).bands(pts, 4)
    d = np.abs(bI - bII).max()
    checks.add("bands of I and II identical", d < 1e-10, f"max |dw| {d:.1e}",
               "< 1e-10 (II is the inversion image of I; time reversal makes w(k) = w(-k))")
    lo, hi = bI[:, 0].max(), bI[:, 1].min()  # band extrema lie on the irreducible path for this lattice
    g = dict(lo=lo, hi=hi, mid=(lo + hi) / 2, rel=(hi - lo) / ((hi + lo) / 2))
    checks.report("band 1-2 gap of crystal I", f"{lo:.4f} - {hi:.4f} ({100 * g['rel']:.1f} %)",
                  "a/lambda; band 1 tops out at K, band 2 bottoms out at M")
    checks.report("lattice constant for a 1550 nm midgap", f"{1550 * g['mid']:.0f} nm",
                  f"rods {1550 * g['mid'] * CRYSTAL_I.rA:.0f} / {1550 * g['mid'] * CRYSTAL_I.rB:.0f} nm radius")
    S["bands"] = dict(x=x, ticks=ticks, I=bI, gap=g, dirac=w[:2])
    return g


def berry_stage(checks: exlib.Checks, S: dict) -> None:
    stage("2. Topology (Berry curvature, Fukui-Hatsugai-Suzuki)")
    bI = pwe.PWE(CRYSTAL_I, GMAX).berry(0, N_BERRY)
    bII = pwe.PWE(CRYSTAL_II, GMAX).berry(0, N_BERRY)
    for name, b in (("I", bI), ("II", bII)):
        checks.add(f"total Chern number, crystal {name}", abs(b["C"]) < 1e-9, f"{b['C']:.1e}",
                   "|C| < 1e-9 (time reversal: C = 0; an integer by construction on the closed torus)")
    checks.add("valley Chern numbers cancel", abs(bI["C_K"] + bI["C_Kp"]) < 1e-9,
               f"C_K = {bI['C_K']:+.4f}, C_K' = {bI['C_Kp']:+.4f}", "C_K + C_K' = 0 to 1e-9")
    checks.add("A <-> B flips the valley Chern number", abs(bI["C_K"] + bII["C_K"]) < 1e-6 and abs(bI["C_K"]) > 0.05,
               f"C_K(I) = {bI['C_K']:+.4f}, C_K(II) = {bII['C_K']:+.4f}", "C_K(I) = -C_K(II), |C_K| > 0.05")
    series = [abs(bI["C_K"]) if d == DR else abs(pwe.PWE(pwe.Crystal(R0 + d, R0 - d), GMAX).berry(0, N_BERRY)["C_K"])
              for d in DR_SERIES]
    print("  |C_K| vs rod difference:", ", ".join(f"{d:g}: {c:.4f}" for d, c in zip(DR_SERIES, series)))
    mono = all(b > a for a, b in zip(series, series[1:]))
    # Richardson on the three smallest differences (each half the last): removes the O(d) and O(d^2) terms of 1/2 - |C_K|
    c1, c2, c3 = series[-3:]
    extrap = (8 * c3 - 6 * c2 + c1) / 3
    checks.add("|C_K| grows as the gap closes", mono, " -> ".join(f"{c:.3f}" for c in series),
               f"monotone over rod differences {DR_SERIES}")
    checks.add("massive-Dirac limit |C_K| -> 1/2", abs(extrap - 0.5) < 0.01, f"extrapolated {extrap:.4f}",
               "|C_K(0) - 1/2| < 0.01, Richardson (O(d^2)) on the three smallest rod differences")
    checks.report("valley Chern jump across the I/II wall", f"{abs(bI['C_K'] - bII['C_K']):.3f}",
                  "|C_K(I) - C_K(II)|; it tends to 1 (one edge mode per valley) only as the gap closes")
    S["berry"] = dict(C_I=bI["C"], C_K_I=bI["C_K"], C_K_II=bII["C_K"], F_I=bI["F"], k_c=bI["k_c"],
                      series=dict(zip(DR_SERIES, series)), extrapolated=extrap)


def transport_stage(checks: exlib.Checks, S: dict, g: dict) -> dict:
    stage("3. Transport (FDFD)")
    L = edge.Layout()
    walls = {kind: edge.rods(CRYSTAL_I, CRYSTAL_II, kind, L) for kind in ("straight", "z")}
    contacts = {kind: edge.wall_contacts(r, kind, L) for kind, r in walls.items()}
    sigs = {(d, tuple(sorted(rs))) for c in contacts.values() for d, rs in c.values()}
    checks.add("one wall type on every segment", len(sigs) == 1,
               "; ".join(f"{d:.3f} a, r {rs}" for d, rs in sorted(sigs)) + f" ({sum(len(c) for c in contacts.values())} segment sides)",
               "the nearest rods on both sides of every straight and Z segment: one (distance, radius)")
    # inner 60 % of the gap: near the band edges the edge mode is slow and PML reflections dominate
    f = np.round(np.linspace(g["lo"] + 0.2 * (g["hi"] - g["lo"]), g["hi"] - 0.2 * (g["hi"] - g["lo"]), N_FREQ), 4)
    i_mid = N_FREQ // 2
    rod_sets = {"bulk": edge.rods(CRYSTAL_I, CRYSTAL_I, "none", L), **walls,
                "defect_straight": edge.line_defect(CRYSTAL_I, "straight", L), "defect_z": edge.line_defect(CRYSTAL_I, "z", L)}
    eps = {name: edge.permittivity(r, CRYSTAL_I, L) for name, r in rod_sets.items()}
    exlib.wait_for_timing_lock()
    t0 = time.perf_counter()
    P_out, P_ref, fields = edge.sweep(eps, L, f, keep={"z": i_mid, "defect_z": i_mid})
    wall_s = time.perf_counter() - t0
    print(f"  {len(eps) * len(f)} solves in {wall_s:.0f} s", flush=True)
    # The upstream structure and source are identical in each pair, so the incident wave is too: P_out ratio is the
    # transmission, and the drop in net upstream flux is the reflected power.
    Tz, Rz = P_out["z"] / P_out["straight"], 1 - P_ref["z"] / P_ref["straight"]
    Td, Rd = P_out["defect_z"] / P_out["defect_straight"], 1 - P_ref["defect_z"] / P_ref["defect_straight"]
    bulk = (P_out["bulk"] / P_out["straight"]).max()
    bal = np.abs(Tz + Rz - 1).max()
    checks.add("bulk crystal blocks the gap", bulk < 1e-6, f"max P_bulk / P_wall {bulk:.1e}",
               f"< 1e-6 over a/lambda {f[0]:.3f}-{f[-1]:.3f} (the inner 60 % of the gap)")
    checks.add("edge mode turns two 120-degree corners", Tz.min() > 0.9,
               f"T = {Tz.min():.3f}-{Tz.max():.3f} (mean {Tz.mean():.3f}), R = {Rz.min():.3f}-{Rz.max():.3f}",
               "T > 0.9 at every frequency")
    checks.add("energy balance through the Z", bal < ENERGY_TOL, f"max |T + R - 1| {bal:.3f}",
               f"< {ENERGY_TOL} (lossless and gapped: what is not transmitted is reflected; the residual is PML return)")
    checks.report("trivial line-defect guide, same Z", f"T = {Td.min():.3f}-{Td.max():.3f} (mean {Td.mean():.3f}), "
                  f"R = {Rd.min():.3f}-{Rd.max():.3f}", "a row of rods removed in crystal I; no valley protection")
    S["transport"] = dict(f=f, f_mid=f[i_mid], P_out=P_out, P_ref=P_ref, T_z=Tz, R_z=Rz, T_defect=Td, R_defect=Rd,
                          layout=asdict(L), wall_s=wall_s)
    return {name: (fields[name], eps[name]) for name in ("z", "defect_z")}


def meep_stage(checks: exlib.Checks, S: dict, res: float) -> None:
    stage(f"4. MEEP 2D at {res:g} px/a")
    T, L = S["transport"], edge.Layout()
    f = T["f"]

    def one(kind):
        out = RES / f"meep_{kind}"
        out.mkdir(parents=True, exist_ok=True)
        cfg = dict(kind=kind, res=res, f_lo=f[0] - 0.01, f_hi=f[-1] + 0.01, nfreq=91, up=asdict(CRYSTAL_I),
                   down=asdict(CRYSTAL_II), layout=asdict(L))
        (out / "config.json").write_text(json.dumps(cfg))
        try:  # the timeout includes any wait in the machlock queue (README: MUPPET_SHARE=1)
            rc, wall, _ = exlib.run([exlib.MEEP_PYTHON, HERE / "meep_edge.py", out / "config.json", out / "flux.json"],
                                    HERE, out / "meep.log", label=f"meep valley-hall {kind} res {res:g}", timeout=3 * 3600)
        except subprocess.TimeoutExpired:
            print(f"  {kind}: timed out", flush=True)
            return None
        print(f"  {kind}: rc {rc}, {wall:.0f} s", flush=True)
        return json.loads((out / "flux.json").read_text()) if rc == 0 else None

    with ThreadPoolExecutor(2) as ex:  # the two runs are independent single-core jobs
        straight, z = ex.map(one, ("straight", "z"))
    ok = straight is not None and z is not None
    checks.add("MEEP runs completed", ok, "straight and Z", "rc = 0, flux.json written")
    if not ok:
        return
    fr = np.array(straight["f"])
    ratio = np.array(z["flux"]) / np.array(straight["flux"])
    Tm = np.interp(f, fr, ratio)
    d = np.abs(Tm - T["T_z"]).max()
    checks.add("MEEP Z / straight = FDFD", d < MEEP_TOL, f"max |dT| {d:.3f} (MEEP {Tm.min():.3f}-{Tm.max():.3f})",
               f"< {MEEP_TOL} at the {len(f)} FDFD frequencies")
    S["meep"] = dict(res=res, f=fr, ratio=ratio, T_z_at_f=Tm)


def plot(S: dict, fields: dict | None, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])
    b = S["bands"]
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(b["x"], b["I"], color="C0", lw=1.4)
    ax.axhspan(b["gap"]["lo"], b["gap"]["hi"], color="C1", alpha=0.15, lw=0)
    ax.set_xticks([t for t, _ in b["ticks"]], [lab for _, lab in b["ticks"]])
    ax.set(ylabel="a/λ", title=f"bands, rA = {CRYSTAL_I.rA}, rB = {CRYSTAL_I.rB}", xlim=(b["x"][0], b["x"][-1]))
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[0, 1])
    F, k = S["berry"]["F_I"], S["berry"]["k_c"]
    v = np.abs(F).max()
    sc = ax.scatter(k[..., 0].ravel(), k[..., 1].ravel(), c=F.ravel(), cmap="RdBu_r", vmin=-v, vmax=v, s=14, marker="h")
    for p, lab in ((pwe.K_PT, "K"), (-pwe.K_PT + pwe.B1 + pwe.B2, "K′")):
        ax.annotate(lab, p, xytext=(14, 10), textcoords="offset points", fontsize=11, weight="bold")
    ax.set(aspect=1, title=f"Berry curvature, band 1 (C_K = {S['berry']['C_K_I']:+.3f})", xticks=[], yticks=[])
    fig.colorbar(sc, ax=ax, shrink=0.8, label="plaquette phase")

    ax = fig.add_subplot(gs[0, 2])
    ser = S["berry"]["series"]
    ax.plot(list(ser), list(ser.values()), "o-", label="|C_K|")
    ax.plot([0], [S["berry"]["extrapolated"]], "s", color="C3", label="extrapolated")
    ax.axhline(0.5, color="0.5", ls=":")
    ax.set(xlabel="rod difference (rA - rB)/2", ylabel="|C_K|", title="valley Chern number", xlim=(-0.003, None))
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    if fields is not None:
        T, L = S["transport"], edge.Layout()
        ax = fig.add_subplot(gs[1, 0])
        ax.plot(T["f"], T["T_z"], "o-", label="valley wall: T")
        ax.plot(T["f"], T["R_z"], "o:", color="C0", ms=3, label="valley wall: R")
        ax.plot(T["f"], T["T_defect"], "s-", color="C1", label="line defect: T")
        if "meep" in S:
            m = S["meep"]
            ax.plot(m["f"], m["ratio"], "-", color="C0", alpha=0.5, label=f"valley wall: T, MEEP {m['res']:g} px/a")
        ax.set(xlabel="a/λ", ylabel="through the Z, relative to straight", ylim=(0, 1.15), title="two sharp corners")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        g, _ = edge.grid(L)
        ext = [-L.width / 2, L.width / 2, -L.height / 2, L.height / 2]
        inner = (slice(g.npml, -g.npml), slice(g.npml, -g.npml))
        for col, name, title in ((1, "z", "valley wall"), (2, "defect_z", "line defect")):
            ax = fig.add_subplot(gs[1, col])
            E, eps = fields[name][0][inner], fields[name][1][inner]
            I = np.abs(E) ** 2
            i_ref = int(round((L.x_src + 2.0 - ext[0]) / g.dx))  # scale to the guided field, not the source hotspot
            ax.imshow(I.T / I[i_ref:].max(), origin="lower", extent=ext, cmap="magma", vmax=1.0)
            ax.contour(np.linspace(ext[0], ext[1], eps.shape[0]), np.linspace(ext[2], ext[3], eps.shape[1]), eps.T,
                       levels=[(CRYSTAL_I.eps_rod + 1) / 2], colors="w", linewidths=0.3, alpha=0.6)
            for x, ls in ((L.x_src, "--"), (L.x_ref, "-."), (L.x_out, ":")):
                ax.axvline(x, color="c", lw=0.6, ls=ls)
            ax.set(title=f"|Ez|², {title}, a/λ = {T['f_mid']:.3f}", xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-meep", action="store_true")
    ap.add_argument("--skip-transport", action="store_true", help="bands and topology only (~30 s)")
    ap.add_argument("--meep-res", type=float, default=20.0)
    args = ap.parse_args()
    t0 = time.perf_counter()
    exlib.reset_results(RES)
    checks = exlib.Checks()
    S: dict = {"provenance": exlib.provenance(), "crystal_I": asdict(CRYSTAL_I)}
    with threadpool_limits(1):  # hundreds of ~130 x 130 eigenproblems: 4x faster on one BLAS thread than on twelve
        g = bands_stage(checks, S)
        berry_stage(checks, S)
    fields = None
    if not args.skip_transport:
        fields = transport_stage(checks, S, g)
        if not args.skip_meep:
            meep_stage(checks, S, args.meep_res)
    stage("5. Plot and RESULTS.md")
    plot(S, fields, RES / "valley_hall.png")
    S["checks"] = checks.rows
    S["total_wall_s"] = time.perf_counter() - t0
    S["berry"] = {k: v for k, v in S["berry"].items() if k not in ("F_I", "k_c")}
    exlib.dump_json(RES / "summary.json", S)
    has_meep = "meep" in S
    L = [f"# Valley-Hall edge states: results ({S['provenance']['date']})", "",
         f"Crystal I: rA = {CRYSTAL_I.rA} a, rB = {CRYSTAL_I.rB} a, eps = {CRYSTAL_I.eps_rod:.2f} rods in air, Ez.", "",
         checks.summary(), "", "## Checks", "", checks.markdown(), ""]
    if fields is not None:
        T = S["transport"]
        L += ["## Through the Z, relative to the straight wall (FDFD)", "",
              "| a/λ | valley T | valley R | line defect T |" + (" MEEP T |" if has_meep else ""),
              "|---|---|---|---|" + ("---|" if has_meep else "")]
        for i, fr in enumerate(T["f"]):
            L.append(f"| {fr:.4f} | {T['T_z'][i]:.3f} | {T['R_z'][i]:.3f} | {T['T_defect'][i]:.3f} |"
                     + (f" {S['meep']['T_z_at_f'][i]:.3f} |" if has_meep else ""))
        L.append("")
    L += ["## Files", "", "- results/summary.json, results/valley_hall.png" + (", results/meep_*/" if has_meep else "")]
    (RES / "RESULTS.md").write_text("\n".join(L) + "\n")
    print(f"\n{'ALL CHECKS PASSED' if checks.all_pass else 'SOME CHECKS FAILED'} ({checks.summary()}) "
          f"in {S['total_wall_s']:.0f}s -> {RES / 'RESULTS.md'}")
    return 0 if checks.all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
