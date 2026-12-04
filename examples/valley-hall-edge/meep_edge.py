"""Independent MEEP 2D check of the edge transmission: same rods and layout as edge.py, time domain.

MEEP gets the rods as cylinders (its own subpixel averaging, not edge.py's cell-averaged eps map), one broadband
Ez line source on the lower wall segment, and a flux plane on the output line. A Z / straight ratio of the two flux
spectra cancels the source spectrum and the injection efficiency, as the FDFD ratio does. Units: a = 1, so MEEP
frequency = a/lambda directly.

    python meep_edge.py config.json out.json      (run by run.py through exlib.run)

config.json: {"kind", "res", "f_lo", "f_hi", "nfreq", "up": Crystal fields, "down": Crystal fields, "layout": Layout
fields}; out.json: {"f", "flux", "wall_s"}.
"""
from __future__ import annotations

import json
import sys
import time

import meep as mp
import numpy as np

import edge
from pwe import Crystal


def flux_spectrum(up: Crystal, down: Crystal, kind: str, L: edge.Layout, res: float, f_lo: float, f_hi: float,
                  nfreq: int = 91, decay: float = 1e-6):
    mp.verbosity(0)
    g, _ = edge.grid(L)
    med = mp.Medium(epsilon=up.eps_rod)
    geom = [mp.Cylinder(radius=r, center=mp.Vector3(x, y), material=med) for x, y, r in edge.rods(up, down, kind, L)]
    fcen, band = (f_lo + f_hi) / 2, f_hi - f_lo
    src = [mp.Source(mp.GaussianSource(fcen, fwidth=1.5 * band), component=mp.Ez,
                     center=mp.Vector3(L.x_src, L.y_src), size=mp.Vector3(0, 2 * L.src_half))]
    sim = mp.Simulation(cell_size=mp.Vector3(g.nx * g.dx, g.ny * g.dx), resolution=res, geometry=geom, sources=src,
                        boundary_layers=[mp.PML(L.pml)], default_material=mp.Medium(epsilon=up.eps_bg))
    fl = sim.add_flux(fcen, band, nfreq, mp.FluxRegion(center=mp.Vector3(L.x_out, 0), size=mp.Vector3(0, L.height)))
    t0 = time.perf_counter()
    sim.run(until_after_sources=mp.stop_when_dft_decayed(decay))
    return np.array(mp.get_flux_freqs(fl)), np.array(mp.get_fluxes(fl)), time.perf_counter() - t0


def main() -> int:
    cfg = json.loads(open(sys.argv[1]).read())
    f, flux, wall = flux_spectrum(Crystal(**cfg["up"]), Crystal(**cfg["down"]), cfg["kind"], edge.Layout(**cfg["layout"]),
                                  cfg["res"], cfg["f_lo"], cfg["f_hi"], cfg["nfreq"])
    with open(sys.argv[2], "w") as fh:
        json.dump(dict(f=f.tolist(), flux=flux.tolist(), wall_s=wall), fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
