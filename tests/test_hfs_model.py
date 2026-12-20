"""
test_hfs_model.py
Tests for HFSModel

Copyright(C) 2024-2026 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import pickle

import pytest
import numpy as np
import pymc as pm

from bayes_spec import SpecData
from bayes_hfs import HFSModel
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


def test_hfs_model():
    # 13CN transitions are near 108.6 GHz
    freq_axis = np.linspace(108600.0, 108700.0, 1000)
    brightness = np.random.randn(1000)
    data = {"observation": SpecData(freq_axis, brightness, 1.0)}

    # CTEX
    model = HFSModel(_MOL_DATA, data, n_clouds=1, baseline_degree=1)
    model.add_priors()
    model.add_likelihood()
    assert model._validate()
    # finite log-probability at the initial point
    point = model.model.initial_point()
    logp = model.model.compile_logp()
    assert np.isfinite(logp(point))

    # non-CTEX
    model = HFSModel(_MOL_DATA, data, n_clouds=1, baseline_degree=1)
    model.add_priors(assume_CTEX=False)
    model.add_likelihood()
    assert model._validate()
    # finite log-probability at the initial point
    point = model.model.initial_point()
    logp = model.model.compile_logp()
    assert np.isfinite(logp(point))

    # non-CTEX, centered and partially centered deviations from CTEX
    for centering in [0.5, 1.0]:
        model = HFSModel(_MOL_DATA, data, n_clouds=1, baseline_degree=1)
        model.add_priors(assume_CTEX=False, CTEX_centering=centering)
        model.add_likelihood()
        assert model._validate()
        # one fewer free component than states (the log weights sum to zero)
        n_states = len(_MOL_DATA["states"]["state"])
        assert model.model.coords["state_zerosum"] == tuple(range(n_states - 1))
        point = model.model.initial_point()
        logp = model.model.compile_logp()
        assert np.isfinite(logp(point))
    with pytest.raises(ValueError):
        model = HFSModel(_MOL_DATA, data, n_clouds=1, baseline_degree=1)
        model.add_priors(assume_CTEX=False, CTEX_centering=1.5)

    # ripples
    model = HFSModel(_MOL_DATA, data, n_clouds=1, baseline_degree=1, ripples=True)
    model.add_priors()
    model.add_likelihood()
    assert model._validate()
    # finite log-probability at the initial point
    point = model.model.initial_point()
    logp = model.model.compile_logp()
    assert np.isfinite(logp(point))


def test_hfs_model_CTEX_centering_prior():
    # the centering changes the sampler coordinates, not the prior on the statistical weights
    freq_axis = np.linspace(108600.0, 108700.0, 1000)
    brightness = np.random.randn(1000)
    data = {"observation": SpecData(freq_axis, brightness, 1.0)}
    log_weights = {}
    for centering in [0.0, 0.5, 1.0]:
        model = HFSModel(_MOL_DATA, data, n_clouds=1, baseline_degree=1)
        model.add_priors(assume_CTEX=False, CTEX_centering=centering)
        model.add_likelihood()
        weights = pm.draw(model.model["weights"], draws=20_000, random_seed=1234)
        log_weights[centering] = np.log(weights[:, 0, :])
    for centering in [0.5, 1.0]:
        assert np.allclose(
            log_weights[centering].mean(axis=0), log_weights[0.0].mean(axis=0), atol=0.02
        )
        assert np.allclose(
            log_weights[centering].std(axis=0), log_weights[0.0].std(axis=0), rtol=0.05
        )
