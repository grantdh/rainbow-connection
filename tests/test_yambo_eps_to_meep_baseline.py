"""Baseline regression tests for lib/converters/yambo_eps_to_meep.py.

Recorded before packaging the converter into muppet.converters to verify that
numerical behavior and CLI outputs remain unchanged after the move.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CONVERTER_PATH = REPO_ROOT / "lib" / "converters" / "yambo_eps_to_meep.py"


def _load_legacy_converter():
    spec = importlib.util.spec_from_file_location("yambo_eps_to_meep_legacy", CONVERTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_spectra(conv):
    energy = np.linspace(0.0, 8.0, 81)
    bse_eps = conv.lorentzian_eps(
        energy,
        2.0,
        [(2.0, 0.5, 4.0), (4.5, 0.6, 3.0), (6.5, 0.8, 1.5)],
    )
    ip_eps = conv.lorentzian_eps(
        energy,
        2.5,
        [(2.4, 0.45, 3.5), (5.0, 0.65, 2.5)],
    )
    return energy, bse_eps, ip_eps


def _write_yambo_eps_file(path: pathlib.Path, energy, eps_bse, eps_ip, *, resonant: bool = False):
    header_gf = "# Green`s Function : Resonant" if resonant else "# Green`s Function : Retarded"
    lines = [
        "# Yambo synthetic test spectrum",
        "#",
        header_gf,
        "# E/ev[1]  EPS-Im[2]  EPS-Re[3]  EPSo-Im[4]  EPSo-Re[5]",
        "",
    ]
    for e, b, p in zip(energy, eps_bse, eps_ip):
        lines.append(
            f"{e:12.6f} {b.imag:16.10f} {b.real:16.10f} {p.imag:16.10f} {p.real:16.10f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_lorentzian_eps_baseline():
    conv = _load_legacy_converter()
    energy, bse_eps, _ = _synthetic_spectra(conv)

    expected_real = np.array([
        10.5,
        7.372154033951761,
        13.919603946722928,
        4.216788461027155,
        -2.319149248203714,
    ])
    expected_imag = np.array([
        0.0,
        16.343759304826783,
        6.626483925329389,
        5.782678935846011,
        0.957303741964025,
    ])
    np.testing.assert_allclose(bse_eps[::20].real, expected_real, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bse_eps[::20].imag, expected_imag, rtol=1e-12, atol=1e-12)
    assert energy[0] == 0.0 and energy[-1] == 8.0


def test_ev_to_meep_freq_baseline():
    conv = _load_legacy_converter()
    assert conv.eV_to_meep_freq(2.0) == pytest.approx(1.6131087931060375, rel=1e-12)
    assert conv.eV_to_meep_freq(4.5) == pytest.approx(3.6294947844885845, rel=1e-12)


def test_read_yambo_eps_baseline(tmp_path: pathlib.Path):
    conv = _load_legacy_converter()
    energy, bse_eps, ip_eps = _synthetic_spectra(conv)

    full_file = tmp_path / "o-synth.eps_q1_diago_bse"
    _write_yambo_eps_file(full_file, energy, bse_eps, ip_eps, resonant=False)
    data = conv.read_yambo_eps(str(full_file))

    assert data["resonant_only"] is False
    assert len(data["energy_eV"]) == 81
    np.testing.assert_allclose(data["energy_eV"], energy, rtol=0, atol=1e-6)
    np.testing.assert_allclose(data["eps1_bse"], bse_eps.real, rtol=0, atol=1e-9)
    np.testing.assert_allclose(data["eps2_bse"], bse_eps.imag, rtol=0, atol=1e-9)
    np.testing.assert_allclose(data["eps1_ip"], ip_eps.real, rtol=0, atol=1e-9)
    np.testing.assert_allclose(data["eps2_ip"], ip_eps.imag, rtol=0, atol=1e-9)

    res_file = tmp_path / "o-synth_res.eps_q1_diago_bse"
    _write_yambo_eps_file(res_file, energy, bse_eps, ip_eps, resonant=True)
    res_data = conv.read_yambo_eps(str(res_file))
    assert res_data["resonant_only"] is True


def test_add_antiresonant_baseline():
    conv = _load_legacy_converter()
    energy, _, ip_eps = _synthetic_spectra(conv)

    eps1_res = 1.0 + 0.5 * (ip_eps.real - 1.0)
    restored = conv.add_antiresonant(energy, eps1_res, ip_eps.imag, eta=0.1)

    expected = np.array([
        7.7125525345478305,
        9.525611757525516,
        5.273049015507443,
        -0.10020119127243432,
        1.6207623584381343,
    ])
    np.testing.assert_allclose(restored[::20], expected, rtol=1e-12, atol=1e-12)


def test_fit_lorentzian_bse_two_pole_baseline():
    conv = _load_legacy_converter()
    energy, bse_eps, _ = _synthetic_spectra(conv)

    eps_inf, poles, result = conv.fit_lorentzian(
        energy, bse_eps.real, bse_eps.imag, n_poles=2
    )

    assert result.success
    assert eps_inf == pytest.approx(3.237046851866782, rel=1e-5, abs=1e-6)
    assert len(poles) == 2

    expected_poles = [
        {"omega_eV": 1.997150586213071, "gamma_eV": 0.4888497733856152, "sigma": 3.895962497420761},
        {"omega_eV": 4.516229410999539, "gamma_eV": 0.7195996654254654, "sigma": 3.3669906507124567},
    ]
    for got, exp in zip(poles, expected_poles):
        for key in ("omega_eV", "gamma_eV", "sigma"):
            assert got[key] == pytest.approx(exp[key], rel=1e-5, abs=1e-6)

    assert eps_inf + sum(p["sigma"] for p in poles) == pytest.approx(10.5, rel=1e-12, abs=1e-12)
    assert result.cost == pytest.approx(2.179779634366258, rel=1e-6, abs=1e-8)

    fitted = conv.lorentzian_eps(
        energy, eps_inf, [(p["omega_eV"], p["gamma_eV"], p["sigma"]) for p in poles]
    )
    rms1 = float(np.sqrt(np.mean((fitted.real - bse_eps.real) ** 2)))
    rms2 = float(np.sqrt(np.mean((fitted.imag - bse_eps.imag) ** 2)))
    assert rms1 == pytest.approx(2.9507484835407354, rel=1e-5, abs=1e-6)
    assert rms2 == pytest.approx(3.3120749992577045, rel=1e-5, abs=1e-6)


def test_fit_lorentzian_exact_two_pole_recovery_baseline():
    conv = _load_legacy_converter()
    energy, _, ip_eps = _synthetic_spectra(conv)

    eps_inf, poles, result = conv.fit_lorentzian(
        energy, ip_eps.real, ip_eps.imag, n_poles=2
    )

    assert result.success
    assert eps_inf == pytest.approx(2.5, rel=1e-6, abs=1e-6)
    expected_poles = [
        {"omega_eV": 2.4, "gamma_eV": 0.45, "sigma": 3.5},
        {"omega_eV": 5.0, "gamma_eV": 0.65, "sigma": 2.5},
    ]
    for got, exp in zip(poles, expected_poles):
        for key in ("omega_eV", "gamma_eV", "sigma"):
            assert got[key] == pytest.approx(exp[key], rel=1e-6, abs=1e-6)
    assert result.cost < 1e-12


def test_fit_lorentzian_rejects_nonphysical_static_eps():
    conv = _load_legacy_converter()
    energy = np.linspace(0.0, 5.0, 21)
    eps1 = np.full_like(energy, 0.8)
    eps2 = np.zeros_like(energy)

    with pytest.raises(ValueError, match="no Lorentz model"):
        conv.fit_lorentzian(energy, eps1, eps2, n_poles=2)


def test_generate_meep_code_baseline():
    conv = _load_legacy_converter()
    poles = [
        {"omega_eV": 2.4, "gamma_eV": 0.45, "sigma": 3.5},
        {"omega_eV": 5.0, "gamma_eV": 0.65, "sigma": 2.5},
    ]
    code = conv.generate_meep_code(2.5, poles, material_name="synth_mat")
    expected = "\n".join([
        "import meep as mp",
        "",
        "# Material fitted from Yambo BSE: synth_mat",
        "# ε(ω) = ε_∞ + Σ σ_n ω_n² / (ω_n² - ω² - iγ_n ω)",
        "#",
        "# ε_∞ = 2.5000",
        "#",
        "susceptibilities = [",
        "    mp.LorentzianSusceptibility(frequency=1.935731, gamma=0.362949, sigma=3.500000),  # pole 1: ω=2.400 eV, γ=0.450 eV",
        "    mp.LorentzianSusceptibility(frequency=4.032772, gamma=0.524260, sigma=2.500000),  # pole 2: ω=5.000 eV, γ=0.650 eV",
        "]",
        "",
        "synth_mat = mp.Medium(",
        "    epsilon=2.5000,",
        "    E_susceptibilities=susceptibilities,",
        ")",
        "",
        "# Usage in simulation:",
        "# geometry = [mp.Block(material=synth_mat, ...)]",
    ])
    assert code == expected


def test_legacy_cli_baseline(tmp_path: pathlib.Path):
    conv = _load_legacy_converter()
    energy, bse_eps, ip_eps = _synthetic_spectra(conv)

    eps_file = tmp_path / "o-synth.eps_q1_diago_bse"
    _write_yambo_eps_file(eps_file, energy, bse_eps, ip_eps, resonant=False)

    # BSE fit via CLI from an arbitrary working directory
    out_bse = tmp_path / "out_bse.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(CONVERTER_PATH),
            str(eps_file),
            "--poles",
            "2",
            "--output",
            str(out_bse),
            "--name",
            "synth_bse",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MEEP material definition:" in proc.stdout
    bse_json = json.loads(out_bse.read_text(encoding="utf-8"))
    assert bse_json["source_file"] == "o-synth.eps_q1_diago_bse"
    assert bse_json["spectrum_type"] == "BSE"
    assert bse_json["antiresonant_restored"] is False
    assert bse_json["eps_static"] == pytest.approx(10.5, rel=1e-9)
    assert bse_json["eps_inf"] == pytest.approx(3.2370468283113287, rel=1e-5, abs=1e-6)
    assert bse_json["fit_residual"] == pytest.approx(2.1797796346622365, rel=1e-6, abs=1e-8)
    assert bse_json["rms_eps1"] == pytest.approx(2.9507473695213626, rel=1e-5, abs=1e-6)
    assert bse_json["rms_eps2"] == pytest.approx(3.312077021103107, rel=1e-5, abs=1e-6)
    assert bse_json["energy_range_eV"] == [0.0, 8.0]
    assert bse_json["meep_code"] == conv.generate_meep_code(
        bse_json["eps_inf"], bse_json["poles"], material_name="synth_bse"
    )

    # IP fit via --use-ip
    out_ip = tmp_path / "out_ip.json"
    subprocess.run(
        [
            sys.executable,
            str(CONVERTER_PATH),
            str(eps_file),
            "--poles",
            "2",
            "--use-ip",
            "--output",
            str(out_ip),
            "--name",
            "synth_ip",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    ip_json = json.loads(out_ip.read_text(encoding="utf-8"))
    assert ip_json["spectrum_type"] == "IP"
    assert ip_json["eps_static"] == pytest.approx(8.5, rel=1e-9)
    assert ip_json["eps_inf"] == pytest.approx(2.5, rel=1e-6, abs=1e-6)
    assert ip_json["fit_residual"] < 1e-12

    # Resonant-only spectrum via CLI (restores anti-resonant term automatically)
    res_file = tmp_path / "o-synth_res.eps_q1_diago_bse"
    res_bse = (1.0 + 0.5 * (ip_eps.real - 1.0)) + 1j * ip_eps.imag
    _write_yambo_eps_file(res_file, energy, res_bse, res_bse, resonant=True)

    out_res = tmp_path / "out_res.json"
    subprocess.run(
        [
            sys.executable,
            str(CONVERTER_PATH),
            str(res_file),
            "--poles",
            "2",
            "--output",
            str(out_res),
            "--name",
            "synth_res",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    res_json = json.loads(out_res.read_text(encoding="utf-8"))
    assert res_json["antiresonant_restored"] is True
    assert res_json["eps_static"] == pytest.approx(7.712552534531206, rel=1e-9)
    assert res_json["eps_inf"] == pytest.approx(3.0872436431138026, rel=1e-5, abs=1e-6)
    assert res_json["fit_residual"] == pytest.approx(0.7541044821128967, rel=1e-6, abs=1e-8)
    assert res_json["rms_eps1"] == pytest.approx(0.8430138398253901, rel=1e-5, abs=1e-6)
    assert res_json["rms_eps2"] == pytest.approx(2.0837714564535545, rel=1e-5, abs=1e-6)
