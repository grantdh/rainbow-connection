"""Tests for the packaged muppet.converters module and legacy shim parity."""

from __future__ import annotations

import importlib
import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import muppet
import muppet.converters
from muppet.converters import (
    add_antiresonant,
    eV_to_meep_freq,
    fit_lorentzian,
    generate_meep_code,
    lorentzian_eps,
    read_yambo_eps,
    yambo_eps_to_meep,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
LEGACY_PATH = REPO_ROOT / "lib" / "converters" / "yambo_eps_to_meep.py"


def _load_legacy_module():
    spec = importlib.util.spec_from_file_location("yambo_eps_to_meep_shim_check", LEGACY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_muppet_package_exports():
    assert isinstance(muppet.__version__, str) and muppet.__version__

    mod_direct = importlib.import_module("muppet.converters.yambo_eps_to_meep")
    assert yambo_eps_to_meep is mod_direct
    assert muppet.converters.yambo_eps_to_meep is mod_direct

    assert read_yambo_eps is mod_direct.read_yambo_eps
    assert add_antiresonant is mod_direct.add_antiresonant
    assert lorentzian_eps is mod_direct.lorentzian_eps
    assert fit_lorentzian is mod_direct.fit_lorentzian
    assert eV_to_meep_freq is mod_direct.eV_to_meep_freq
    assert generate_meep_code is mod_direct.generate_meep_code

    exported = dir(muppet.converters)
    assert "yambo_eps_to_meep" in exported
    assert "fit_lorentzian" in exported

    with pytest.raises(AttributeError):
        getattr(muppet.converters, "nonexistent_converter")


def test_legacy_path_matches_package_module():
    legacy = _load_legacy_module()

    for name in (
        "read_yambo_eps",
        "add_antiresonant",
        "lorentzian_eps",
        "fit_lorentzian",
        "eV_to_meep_freq",
        "generate_meep_code",
        "main",
    ):
        assert getattr(legacy, name) is getattr(yambo_eps_to_meep, name)

    energy = np.linspace(0.0, 6.0, 61)
    eps = lorentzian_eps(energy, 2.2, [(2.5, 0.5, 4.0)])
    pkg_inf, pkg_poles, pkg_res = fit_lorentzian(energy, eps.real, eps.imag, n_poles=1)
    leg_inf, leg_poles, leg_res = legacy.fit_lorentzian(energy, eps.real, eps.imag, n_poles=1)

    assert pkg_inf == leg_inf
    assert pkg_poles == leg_poles
    assert pkg_res.cost == leg_res.cost


def test_module_and_legacy_cli_produce_identical_output(tmp_path: pathlib.Path):
    energy = np.linspace(0.0, 8.0, 81)
    bse_eps = lorentzian_eps(
        energy, 2.0, [(2.0, 0.5, 4.0), (4.5, 0.6, 3.0), (6.5, 0.8, 1.5)]
    )
    ip_eps = lorentzian_eps(energy, 2.5, [(2.4, 0.45, 3.5), (5.0, 0.65, 2.5)])

    eps_file = tmp_path / "o-cli_check.eps_q1_diago_bse"
    lines = [
        "# Green`s Function : Retarded",
        "# E/ev[1]  EPS-Im[2]  EPS-Re[3]  EPSo-Im[4]  EPSo-Re[5]",
    ]
    for e, b, p in zip(energy, bse_eps, ip_eps):
        lines.append(
            f"{e:12.6f} {b.imag:16.10f} {b.real:16.10f} {p.imag:16.10f} {p.real:16.10f}"
        )
    eps_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_legacy = tmp_path / "legacy.json"
    out_module = tmp_path / "module.json"

    proc_legacy = subprocess.run(
        [
            sys.executable,
            str(LEGACY_PATH),
            str(eps_file),
            "--poles",
            "2",
            "--output",
            str(out_legacy),
            "--name",
            "parity_mat",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    proc_module = subprocess.run(
        [
            sys.executable,
            "-m",
            "muppet.converters.yambo_eps_to_meep",
            str(eps_file),
            "--poles",
            "2",
            "--output",
            str(out_module),
            "--name",
            "parity_mat",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert proc_legacy.stderr == ""
    assert proc_module.stderr == ""
    assert json.loads(out_legacy.read_text(encoding="utf-8")) == json.loads(
        out_module.read_text(encoding="utf-8")
    )
