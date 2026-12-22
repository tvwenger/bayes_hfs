"""
test_utils.py
tests for utils.py

Copyright(C) 2024-2026 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import pytest
import pickle

import pytensor.tensor as pt

import numpy as np

from bayes_hfs import utils


def test_get_molecule_data():
    with pytest.raises(ValueError):
        utils.get_molecule_data(molecule="BAD MOLECULE NAME")

    try:
        data, metadata = utils.get_molecule_data("C-13-N", fmin=100.0, fmax=200.0)
    except:
        with open("docs/source/notebooks/mol_data_13CN.pkl", "rb") as f:
            data = pickle.load(f)
        with open("docs/source/notebooks/mol_metadata_13CN.pkl", "rb") as f:
            metadata = pickle.load(f)

    data["GLO"] = 2 * data["F1l"] + 1

    _ = utils.supplement_molecule_data(data, metadata)


def test_calc_one_minus_exp_over_x():
    x = pt.dvector("x")
    f = utils.calc_one_minus_exp_over_x(x)
    g = pt.grad(f.sum(), x)
    vals = np.array([-30.0, -1.0, -1.0e-5, 0.0, 1.0e-5, 1.0e-3, 1.0, 30.0])
    fv = f.eval({x: vals})
    gv = g.eval({x: vals})
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.where(vals == 0.0, 1.0, -np.expm1(-vals) / vals)
    assert np.allclose(fv, expected, rtol=1.0e-9)
    assert np.all(np.isfinite(gv))
    assert gv[3] == pytest.approx(-0.5)


def test_species_tex():
    assert utils.species_tex("12CN") == "CN"
    assert utils.species_tex("13CN") == "{}^{13}CN"
    assert utils.species_tex("12CN-1") == "CN-1"
    assert utils.species_tex("13CN-2") == "{}^{13}CN-2"
    assert utils.species_tex("28SiO") == "SiO"
    assert utils.species_tex("29SiO") == "{}^{29}SiO"
    assert utils.species_tex("CN") == "CN"
    assert utils.species_tex("observation") == "observation"


def test_relabel_data_keys():
    var_name_map = {
        "baseline_12CN-1_norm": r"$\beta_{\rm 12CN-1}$",
        "baseline_13CN_norm": r"$\beta_{\rm 13CN}$",
        "ripple_13CN_weight": r"$w_{\rm 13CN}$",
        "velocity": r"$V_{\rm LSR}$ (km s$^{-1}$)",
    }
    utils.relabel_data_keys(var_name_map, ["12CN-1", "13CN"])
    assert var_name_map["baseline_12CN-1_norm"] == r"$\beta_{\rm CN-1}$"
    assert var_name_map["baseline_13CN_norm"] == r"$\beta_{\rm {}^{13}CN}$"
    assert var_name_map["ripple_13CN_weight"] == r"$w_{\rm {}^{13}CN}$"
    assert var_name_map["velocity"] == r"$V_{\rm LSR}$ (km s$^{-1}$)"


def test_zerosum_basis():
    for n in [2, 7, 14]:
        basis = utils.zerosum_basis(n)
        assert basis.shape == (n, n - 1)
        # orthonormal, and every basis vector sums to zero
        assert np.allclose(basis.T @ basis, np.eye(n - 1))
        assert np.allclose(basis.sum(axis=0), 0.0)
        # the projection onto the basis removes the mean
        x = np.arange(n, dtype=float) ** 2
        assert np.allclose(basis @ (basis.T @ x), x - x.mean())
