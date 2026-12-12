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
