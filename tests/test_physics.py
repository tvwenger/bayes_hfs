"""
test_physics.py
tests for physics.py

Copyright(C) 2024-2026 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import pickle
import pytest
import numpy as np
import pytensor.tensor as pt

from bayes_hfs import physics
from bayes_hfs import utils

try:
    _MOL_DATA, _MOL_METADATA = utils.get_molecule_data("C-13-N", fmin=100.0, fmax=200.0)
except:
    with open("docs/source/notebooks/mol_data_13CN.pkl", "rb") as f:
        _MOL_DATA = pickle.load(f)
    with open("docs/source/notebooks/mol_metadata_13CN.pkl", "rb") as f:
        _MOL_METADATA = pickle.load(f)
_MOL_DATA["GLO"] = 2 * _MOL_DATA["F1l"] + 1
_MOL_DATA = utils.supplement_molecule_data(_MOL_DATA, _MOL_METADATA)


def test_gaussian():
    x = np.linspace(-10.0, 10.0, 101)
    y = physics.gaussian(x, 0.0, 1.0).eval()
    assert not np.any(np.isnan(y))


def test_calc_frequency():
    velocity = np.linspace(-10.0, 10.0, 101)
    frequency = physics.calc_frequency(_MOL_DATA["freq"][:, None], velocity)
    assert not np.any(np.isnan(frequency))


def test_calc_fwhm_freq():
    fwhm = np.array([10.0, 20.0, 30.0])
    fwhm_freq = physics.calc_fwhm_freq(_MOL_DATA["freq"][:, None], fwhm)
    assert not np.any(np.isnan(fwhm_freq))


def test_calc_stat_weight():
    g = 6.0
    E = 5.0
    Tex = 2.0
    stat_weight = physics.calc_stat_weight(g, E, Tex).eval()
    assert not np.isnan(stat_weight)


def test_calc_boltz_factor():
    freq = 112000.0
    Tex = 5.0
    boltz_factor = physics.calc_boltz_factor(freq, Tex).eval()
    assert not np.isnan(boltz_factor)


def test_calc_Tex():
    freq = 112000.0
    boltz_factor = 0.5
    Tex = physics.calc_Tex(freq, boltz_factor).eval()
    assert not np.isnan(Tex)


def test_calc_optical_depth():
    freq = 112000.0
    gu = 6.0
    gl = 2.0
    Nu = 5.0e11
    Nl = 1.0e12
    Aul = 1.0e-12
    optical_depth = physics.calc_optical_depth(freq, gl, gu, Nl, Nu, Aul)
    assert not np.isnan(optical_depth)


def test_calc_TR_tau():
    freq = 112000.0
    Nu = 5.0e11
    Aul = 1.0e-12
    TR_tau = physics.calc_TR_tau(freq, Nu, Aul)
    assert not np.isnan(TR_tau)


def test_calc_line_profile():
    freq_axis = np.linspace(113470.0, 113530.0, 500)
    velocity = np.array([-5.0, 5.0])
    fwhm = np.array([3.0, 5.0])
    line_profile = physics.calc_line_profile(
        _MOL_DATA, freq_axis, velocity, fwhm
    ).eval()
    assert line_profile.shape == (500, len(_MOL_DATA["freq"]), 2)
    assert not np.any(np.isnan(line_profile))


def test_radiative_transfer():
    freq_axis = np.linspace(113470.0, 113530.0, 500)
    tau_spectra = np.random.uniform(0.0, 1.0, size=(500, len(_MOL_DATA["freq"]), 2))
    TR_tau_spectra = np.random.uniform(0.0, 1.0, size=(500, len(_MOL_DATA["freq"]), 2))
    bg_temp = 2.7
    brightness = physics.radiative_transfer(
        freq_axis, tau_spectra, TR_tau_spectra, bg_temp
    ).eval()
    assert brightness.shape == (500,)
    assert not np.any(np.isnan(brightness))


def _bg(freq, bg_temp):
    # R-J equivalent brightness temperature of the background
    return physics._H_K_B_K_MHz * freq / np.expm1(physics._H_K_B_K_MHz * freq / bg_temp)


def test_radiative_transfer_limits():
    freq_axis = np.array([113000.0])
    bg_temp = 2.7
    TR = 5.0
    TR_bg = _bg(freq_axis, bg_temp)

    # optically thin
    tau = 1.0e-6
    brightness = physics.radiative_transfer(
        freq_axis, np.array([[[tau]]]), np.array([[[TR * tau]]]), bg_temp
    ).eval()
    assert brightness == pytest.approx((TR - TR_bg) * tau, rel=1.0e-4)

    # optically thick
    tau = 50.0
    brightness = physics.radiative_transfer(
        freq_axis, np.array([[[tau]]]), np.array([[[TR * tau]]]), bg_temp
    ).eval()
    assert brightness == pytest.approx(TR - TR_bg)

    # two overlapping transitions in one cloud
    tau = 2.0
    brightness = physics.radiative_transfer(
        freq_axis,
        np.array([[[tau], [tau]]]),
        np.array([[[TR * tau], [TR * tau]]]),
        bg_temp,
    ).eval()
    expected = (TR - TR_bg) * (1.0 - np.exp(-2.0 * tau))
    assert brightness == pytest.approx(expected)
    assert np.all(brightness < TR - TR_bg)

    # two clouds, where the nearest cloud absorbs the farthest cloud
    tau = np.array([1.0, 2.0])
    TR = np.array([3.0, 6.0])
    brightness = physics.radiative_transfer(
        freq_axis, tau[None, None, :], (TR * tau)[None, None, :], bg_temp
    ).eval()
    expected = (
        TR[0] * (1.0 - np.exp(-tau[0]))
        + TR[1] * (1.0 - np.exp(-tau[1])) * np.exp(-tau[0])
        + TR_bg * np.exp(-tau.sum())
        - TR_bg
    )
    assert brightness == pytest.approx(expected)


def test_TR_tau_CTEX():
    # Under CTEX, TR_tau / tau is the radiation temperature at Tex
    freq = 112000.0
    gu = 6.0
    gl = 2.0
    Aul = 1.0e-5
    Tex = 5.0
    Nl = 1.0e12
    Nu = Nl * gu / gl * np.exp(-physics._H_K_B_K_MHz * freq / Tex)
    tau = physics.calc_optical_depth(freq, gl, gu, Nl, Nu, Aul)
    TR_tau = physics.calc_TR_tau(freq, Nu, Aul)
    assert TR_tau / tau == pytest.approx(_bg(freq, Tex))
