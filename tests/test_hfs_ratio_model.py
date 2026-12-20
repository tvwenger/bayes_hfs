"""
test_hfs_ratio_model.py
tests for HFSRatioModel

Copyright(C) 2024-2026 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import pickle
import pytest
import numpy as np

from bayes_spec import SpecData
from bayes_hfs import HFSRatioModel
from bayes_hfs import utils

try:
    _MOL_DATA_12CN, _MOL_METADATA_12CN = utils.get_molecule_data(
        "CN, v=0,1", fmin=100.0, fmax=200.0
    )
except:
    with open("docs/source/notebooks/mol_data_12CN.pkl", "rb") as f:
        _MOL_DATA_12CN = pickle.load(f)
    with open("docs/source/notebooks/mol_metadata_12CN.pkl", "rb") as f:
        _MOL_METADATA_12CN = pickle.load(f)
_MOL_DATA_12CN = _MOL_DATA_12CN[_MOL_DATA_12CN["Kl"] == 0]
_MOL_DATA_12CN["GLO"] = 2 * _MOL_DATA_12CN["F1l"]
_MOL_DATA_12CN = utils.supplement_molecule_data(_MOL_DATA_12CN, _MOL_METADATA_12CN)

try:
    _MOL_DATA_13CN, _MOL_METADATA_13CN = utils.get_molecule_data(
        "C-13-N", fmin=100.0, fmax=200.0
    )
except:
    with open("docs/source/notebooks/mol_data_13CN.pkl", "rb") as f:
        _MOL_DATA_13CN = pickle.load(f)
    with open("docs/source/notebooks/mol_metadata_13CN.pkl", "rb") as f:
        _MOL_METADATA_13CN = pickle.load(f)
_MOL_DATA_13CN["GLO"] = 2 * _MOL_DATA_13CN["F1l"] + 1
_MOL_DATA_13CN = utils.supplement_molecule_data(_MOL_DATA_13CN, _MOL_METADATA_13CN)


def test_hfs_ratio_model():
    freq_axis_12CN = np.linspace(113470.0, 113530.0, 1000)
    freq_axis_13CN = np.linspace(108600.0, 108700.0, 1000)
    brightness = np.random.randn(1000)
    data = {
        "12CN": SpecData(freq_axis_12CN, brightness, 1.0),
        "13CN": SpecData(freq_axis_13CN, brightness, 1.0),
    }
    mol_keys = {
        "12CN": ["12CN"],
        "13CN": ["13CN"],
    }

    # Assume CTEX both
    model = HFSRatioModel(
        _MOL_DATA_12CN, _MOL_DATA_13CN, mol_keys, data, n_clouds=1, baseline_degree=1
    )
    model.add_priors()
    model.add_likelihood()
    assert model._validate()
    # finite log-probability at the initial point
    point = model.model.initial_point()
    logp = model.model.compile_logp()
    assert np.isfinite(logp(point))

    # Assume CTEX neither
    model = HFSRatioModel(
        _MOL_DATA_12CN, _MOL_DATA_13CN, mol_keys, data, n_clouds=1, baseline_degree=1
    )
    model.add_priors(assume_CTEX1=False, assume_CTEX2=False)
    model.add_likelihood()
    assert model._validate()
    # finite log-probability at the initial point
    point = model.model.initial_point()
    logp = model.model.compile_logp()
    assert np.isfinite(logp(point))

    # Assume CTEX neither, centered (first species) and partially centered (second species)
    model = HFSRatioModel(
        _MOL_DATA_12CN, _MOL_DATA_13CN, mol_keys, data, n_clouds=1, baseline_degree=1
    )
    model.add_priors(
        assume_CTEX1=False,
        assume_CTEX2=False,
        CTEX_centering1=1.0,
        CTEX_centering2=0.5,
    )
    model.add_likelihood()
    assert model._validate()
    point = model.model.initial_point()
    logp = model.model.compile_logp()
    assert np.isfinite(logp(point))

    # ripples
    model = HFSRatioModel(
        _MOL_DATA_12CN,
        _MOL_DATA_13CN,
        mol_keys,
        data,
        n_clouds=1,
        baseline_degree=1,
        ripples=True,
    )
    model.add_priors()
    model.add_likelihood()
    assert model._validate()
    # species labels
    assert model.var_name_map["ratio"] == r"$N_{\rm tot, {}^{13}CN}/N_{\rm tot, CN}$"
    assert model.var_name_map["Tex_12CN"] == r"$T_{\rm ex, CN}$ (K)"
    assert model.var_name_map["baseline_13CN_norm"] == r"$\beta_{\rm {}^{13}CN}$"
    assert model.var_name_map["ripple_12CN_weight"] == r"$w_{\rm CN}$"
    assert model.var_name_map["noise_13CN"] == r"$\sigma_{\rm {}^{13}CN}$"
    for label in model.var_name_map.values():
        assert "12CN" not in label and "{\\rm 13CN" not in label
    # finite log-probability at the initial point
    point = model.model.initial_point()
    logp = model.model.compile_logp()
    assert np.isfinite(logp(point))


def test_hfs_ratio_model_mol_keys():
    freq_axis = np.linspace(113470.0, 113530.0, 1000)
    brightness = np.random.randn(1000)
    data = {"12CN": SpecData(freq_axis, brightness, 1.0)}

    # SpecData key not in mol_keys
    with pytest.raises(ValueError):
        HFSRatioModel(
            _MOL_DATA_12CN,
            _MOL_DATA_13CN,
            {"12CN": ["12CN-1"], "13CN": ["13CN"]},
            data,
            n_clouds=1,
        )

    # wrong number of species
    with pytest.raises(ValueError):
        HFSRatioModel(
            _MOL_DATA_12CN, _MOL_DATA_13CN, {"12CN": ["12CN"]}, data, n_clouds=1
        )
