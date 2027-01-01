#!/usr/bin/env python3
"""Compatibility shim for ``muppet.converters.yambo_eps_to_meep``.

Preserves the legacy ``lib/converters/yambo_eps_to_meep.py`` import path and
command-line entry point.
"""

from pathlib import Path
import sys

try:
    from muppet.converters.yambo_eps_to_meep import (
        add_antiresonant,
        eV_to_meep_freq,
        fit_lorentzian,
        generate_meep_code,
        lorentzian_eps,
        main,
        read_yambo_eps,
    )
except ModuleNotFoundError as exc:
    if exc.name != "muppet" and not (exc.name and exc.name.startswith("muppet.")):
        raise
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from muppet.converters.yambo_eps_to_meep import (
        add_antiresonant,
        eV_to_meep_freq,
        fit_lorentzian,
        generate_meep_code,
        lorentzian_eps,
        main,
        read_yambo_eps,
    )

__all__ = [
    "read_yambo_eps",
    "add_antiresonant",
    "lorentzian_eps",
    "fit_lorentzian",
    "eV_to_meep_freq",
    "generate_meep_code",
    "main",
]

if __name__ == "__main__":
    main()
