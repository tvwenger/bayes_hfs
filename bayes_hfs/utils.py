"""
utils.py
Hyperfine utilities

Copyright(C) 2024-2026 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

import re

from typing import Iterable

import numpy as np
from numpy.polynomial import Polynomial

import astropy.units as u
import astropy.constants as c
from astropy.table import Table
from astroquery.linelists.cdms import CDMS

import pymc as pm
import pytensor.tensor as pt


def get_molecule_data(
    molecule: str,
    fmin: float = 0.0,
    fmax: float = 10000.0,
) -> tuple:
    """Get molecular transition data from the CDMS database. Lifted heavily from
    pyspeckit's get_molecular_parameters.

    Parameters
    ----------
    molecule : str
        Molecule name
    fmin : float, optional
        Minimum frequency (GHz), by default 0.0
    fmax : float, optional
        Maximum frequency (GHz), by default 10000.0

    Returns
    -------
    astropy.table.Table
        CDMS data
    astropy.table.Row
        CDMS metadata

    Raises
    ------
    ValueError
        Molecule not found in CDMS database
    """
    # get metadata
    species = CDMS.get_species_table()
    if molecule not in species["molecule"]:
        raise ValueError(f"{molecule} not found in database")
    mol_metadata = species[species["molecule"] == molecule][0]

    # get transition data
    mol_data = CDMS.query_lines(
        min_frequency=fmin * u.GHz,
        max_frequency=fmax * u.GHz,
        molecule=f"{mol_metadata['tag']:06d} {molecule}",
    )
    return mol_data, mol_metadata


def supplement_molecule_data(mol_data: Table, mol_metadata: Table) -> dict:
    """Supplement molecular transition data. Lifted heavily from
    pyspeckit's get_molecular_parameters. The user must first prune
    the table to only those transitions they wish to model, and they
    must manually add the lower state degeneracy (GLO) for each
    transition (e.g., mol_data['GLO'] = 2*mol_data['F1l'] + 1).

    Parameters
    ----------
    mol_data : astropy.table.Table
        Molecule data returned by get_molecule_data
    mol_metadata : astropy.table.Row
        Molecule metadata returned by get_molecule_data

    Returns
    -------
    dict
        Molecular transition data, with keys:
        "mol_weight" (float) : Molecular weight (Daltons)
        "freq" (Iterable[float]) : Rest frequencies (MHz)
        "Aul" (Iterable[float]) : Einstein A coefficients (s-1)
        "relative_int" (Iterable[float]) : Relative intensities at 300 K
        "states" (dict) : Unique states, with keys "state" (quantum numbers),
            "deg" (degeneracy), and "E" (energy / k_B; K)
        "state_u_idx" (list[int]) : Index of the upper state of each transition in "states"
        "state_l_idx" (list[int]) : Index of the lower state of each transition in "states"
        "Gu" (Iterable[int]) : Upper state degeneracies
        "Gl" (Iterable[int]) : Lower state degeneracies
    """
    # partition function linear fit parameters
    log10_temps = np.log10(mol_metadata.meta["Temperature (K)"])
    log10_Q = np.array(
        [mol_metadata[key] for key in mol_metadata.keys() if "lg(Q" in key]
    )
    # drop nans
    bad = np.isnan(log10_Q)
    log10_temps = log10_temps[~bad]
    log10_Q = log10_Q[~bad]
    log10_Q_fit = Polynomial.fit(log10_temps, log10_Q, 1).convert()
    log10_Q_terms = log10_Q_fit.coef

    # rest frequencies, degeneracies, and upper energy levels
    freqs = mol_data["FREQ"].quantity
    freq_MHz = freqs.to(u.MHz).value
    degu = np.array(mol_data["GUP"])
    EL = mol_data["ELO"].quantity.to(u.erg, u.spectral())
    dE = freqs.to(u.erg, u.spectral())
    EU = EL + dE

    # need elower, eupper in inverse centimeter units
    elower_icm = mol_data["ELO"].quantity.to(u.cm**-1).value
    eupper_icm = elower_icm + (freqs.to(u.cm**-1, u.spectral()).value)

    # from Brett McGuire
    # https://github.com/bmcguir2/simulate_lte/blob/1f3f7c666946bc88c8d83c53389556a4c75c2bbd/simulate_lte.py#L2580-L2587

    # LGINT: Base 10 logarithm of the integrated intensity in units of nm2 MHz at 300 K.
    # (See Section 3 for conversions to other units.)
    # see also https://cdms.astro.uni-koeln.de/classic/predictions/description.html#description
    CT = 300.0
    logint = np.array(mol_data["LGINT"])  # this should just be a number
    # from CDMS website
    sijmu = (
        (
            np.exp(np.float64(-(elower_icm / 0.695) / CT))
            - np.exp(np.float64(-(eupper_icm / 0.695) / CT))
        )
        ** (-1)
        * ((10**logint) / freq_MHz)
        * (24025.120666)
        * 10.0 ** log10_Q_terms[0]
        * CT ** log10_Q_terms[1]
    )

    # aij formula from CDMS.  Verfied it matched spalatalogue's values
    aij = 1.16395e-20 * freq_MHz**3 * sijmu / degu

    # relative intensity
    relative_int = 10.0**logint
    relative_int = relative_int / relative_int.sum()

    # unique state ID based on quantum numbers
    QNL = [
        f"{row['Jl']} {row['Kl']} {row['vl']} {row['F1l']} {row['F2l']} {row['F3l']}"
        for row in mol_data
    ]
    QNU = [
        f"{row['Ju']} {row['Ku']} {row['vu']} {row['F1u']} {row['F2u']} {row['F3u']}"
        for row in mol_data
    ]

    # Get unique states and degeneracies
    states = np.array(QNL + QNU)
    degs = np.array(list(mol_data["GLO"]) + list(mol_data["GUP"]))

    # Energy/k_B (K)
    Es = np.array(
        [(E / c.k_B.to("erg K-1")).to("K").value for E in list(EL) + list(EU)]
    )

    # Keep unique
    unique_states, unique_idx = np.unique(states, return_index=True)
    unique_states = list(unique_states)
    unique_degs = degs[unique_idx]
    unique_Es = Es[unique_idx]

    states = {
        "state": unique_states,
        "deg": unique_degs,
        "E": unique_Es,
    }
    state_u_idx = [unique_states.index(Qu) for Qu in QNU]
    state_l_idx = [unique_states.index(Ql) for Ql in QNL]

    return {
        "mol_weight": mol_data["MOLWT"][0],  # molecular weight (Daltons)
        "freq": freqs.to(u.MHz).value,  # rest frequency (MHz)
        "Aul": aij,  # Einstein A (s-1)
        "relative_int": relative_int,  # relative intensity
        "states": states,
        "state_u_idx": state_u_idx,
        "state_l_idx": state_l_idx,
        "Gu": unique_degs[state_u_idx],
        "Gl": unique_degs[state_l_idx],
    }


def calc_one_minus_exp_over_x(x: float, eps: float = 1.0e-3) -> float:
    """Evaluate (1 - exp(-x)) / x, which equals one at x = 0. We use a series expansion
    for |x| < eps to avoid dividing by zero.

    Parameters
    ----------
    x : float
        Argument (e.g., optical depth; may be negative)
    eps : float, optional
        Threshold below which the series expansion is used, by default 1.0e-3

    Returns
    -------
    float
        (1 - exp(-x)) / x
    """
    small = pt.lt(pt.abs(x), eps)
    x_safe = pt.switch(small, 1.0, x)
    series = 1.0 - x / 2.0 + x**2.0 / 6.0
    return pt.switch(small, series, -pt.expm1(-x_safe) / x_safe)


# Mass number of the most abundant isotope of common elements. A species name with this
# mass number before the element is written without it (e.g., "12CN" is "CN").
_MAIN_ISOTOPES = {"H": 1, "C": 12, "N": 14, "O": 16, "Si": 28, "S": 32}

# A leading mass number followed by an element symbol (e.g., "13CN", "12CN-1")
_LEADING_ISOTOPE = re.compile(r"^(\d+)([A-Z][a-z]?)")


def species_tex(name: str) -> str:
    """Convert a species name or SpecData key to its TeX representation. A leading
    mass number becomes a superscript, unless it is the mass number of the most
    abundant isotope of that element, in which case it is dropped. The result is meant
    for a roman (``\\rm``) group in math mode, e.g., ``r"$N_{\\rm tot, " +
    species_tex(name) + r"}$"``.

    e.g., "12CN" becomes "CN", "13CN" becomes "{}^{13}CN", and "12CN-1" becomes "CN-1".

    Parameters
    ----------
    name : str
        Species name or SpecData key

    Returns
    -------
    str
        TeX representation
    """
    match = _LEADING_ISOTOPE.match(name)
    if match is None:
        return name
    mass, element = match.groups()
    rest = name[len(mass) :]
    if _MAIN_ISOTOPES.get(element) == int(mass):
        return rest
    return "{}^{" + mass + "}" + rest


def relabel_data_keys(var_name_map: dict, keys: Iterable[str]):
    """Replace raw SpecData keys in the TeX labels that BaseModel builds for each
    dataset (e.g., baseline and ripple parameters) with their species_tex()
    representation. The map is updated in place.

    Parameters
    ----------
    var_name_map : dict
        Map of parameter name to TeX label
    keys : Iterable[str]
        SpecData keys
    """
    for key in keys:
        for name in var_name_map:
            if name.startswith((f"baseline_{key}_", f"ripple_{key}_")):
                var_name_map[name] = var_name_map[name].replace(
                    r"{\rm " + key + "}", r"{\rm " + species_tex(key) + "}"
                )


def add_CTEX_log_weights(
    name: str,
    CTEX_weights,
    CTEX_sigma,
    n_states: int,
    dims: Iterable[str],
    centering: float = 0.0,
):
    """Add the free parameters of the deviations of the state statistical weights from CTEX to the
    current model, and return the log statistical weights (up to a constant per cloud). The prior is

        log_weights ~ Normal(mu=log(CTEX_weights), sigma=CTEX_sigma/sqrt(n_states))

    for any `centering`, which only changes the coordinates that the sampler moves in. With
    `centering = 0` (non-centered), the free parameter is the standard normal log odds
    `z ~ Normal(0, 1)`, and `log_weights = log(CTEX_weights) + CTEX_sigma/sqrt(n_states) * z`. This is
    best when the data do not constrain the weights well (e.g., optically thin lines, or nearly CTEX).
    With `centering = 1` (centered), the free parameter is `log_weights` itself. This is best when the
    data constrain the weights well (e.g., optically thick lines with strong anomalies). In between,
    the parameterization is partially centered (Papaspiliopoulos, Roberts, & Skold 2007): the free
    parameter is `u ~ Normal(c * mu, s**c)` and `log_weights = mu + s**(1 - c) * (u - c * mu)`, where
    `c = centering`, `mu = log(CTEX_weights)`, and `s = CTEX_sigma/sqrt(n_states)`.

    The statistical weights are the softmax of the log weights, which does not change if a constant
    is added to every log weight. With `centering > 0`, that constant would be a free direction that
    only the prior constrains, and which depends on the CTEX excitation temperature and `CTEX_sigma`,
    so the chains would wander along it. So for `centering > 0` the free parameter has
    `n_states - 1` components per cloud: its coordinates in an orthonormal basis of the log weights
    that sum to zero (dimension `{dims[1]}_zerosum`). The prior on the statistical weights is the same.

    Parameters
    ----------
    name : str
        Name of the free parameter
    CTEX_weights : TensorVariable
        CTEX statistical weights (shape: clouds, states)
    CTEX_sigma : TensorVariable
        Scale of the deviations from CTEX (shape: clouds)
    n_states : int
        Number of states
    dims : Iterable[str]
        Dimensions of the free parameter (clouds, states)
    centering : float, optional
        Centering, between 0 (non-centered) and 1 (centered), by default 0.0

    Returns
    -------
    TensorVariable
        Log statistical weights, up to a constant per cloud (shape: clouds, states)

    Raises
    ------
    ValueError
        If centering is not between 0 and 1
    """
    if not 0.0 <= centering <= 1.0:
        raise ValueError("CTEX centering must be between 0 and 1")
    mu = pt.log(CTEX_weights)
    scale = CTEX_sigma[:, None] / np.sqrt(n_states)
    if centering == 0.0:
        log_odds = pm.Normal(name, mu=0.0, sigma=1.0, dims=dims)
        return mu + scale * log_odds

    # coordinates in an orthonormal basis of the log weights that sum to zero
    basis = zerosum_basis(n_states)  # shape: states, states - 1
    model = pm.modelcontext(None)
    zerosum_dim = f"{dims[1]}_zerosum"
    if zerosum_dim not in model.coords:
        model.add_coord(zerosum_dim, np.arange(n_states - 1))
    mu_zerosum = pt.dot(mu, basis)  # shape: clouds, states - 1
    free = pm.Normal(
        name,
        mu=centering * mu_zerosum,
        sigma=scale**centering,
        dims=[dims[0], zerosum_dim],
    )
    log_weights_zerosum = mu_zerosum + scale ** (1.0 - centering) * (
        free - centering * mu_zerosum
    )
    return pt.dot(log_weights_zerosum, basis.T)


def zerosum_basis(n: int) -> np.ndarray:
    """Return an orthonormal basis of the vectors of length `n` whose elements sum to zero (the
    normalized Helmert contrasts).

    Parameters
    ----------
    n : int
        Vector length

    Returns
    -------
    np.ndarray
        Basis vectors in columns (shape: n, n - 1)
    """
    basis = np.zeros((n, n - 1))
    for k in range(1, n):
        basis[:k, k - 1] = 1.0
        basis[k, k - 1] = -float(k)
        basis[:, k - 1] /= np.sqrt(k * (k + 1.0))
    return basis
