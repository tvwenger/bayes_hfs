"""
hfs_model.py
HFSModel definition

Copyright(C) 2024-2026 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

from typing import Iterable

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bayes_spec import BaseModel

from bayes_hfs import physics, utils


class HFSModel(BaseModel):
    """Definition of the HFSModel."""

    def __init__(
        self,
        mol_data: dict,
        *args,
        bg_temp: float = 2.7,
        Beff: float = 1.0,
        Feff: float = 1.0,
        **kwargs,
    ):
        """Initialize a new HFSModel instance

        Parameters
        ----------
        mol_data : dict
            Molecular data dictionary in the format returned by utils.supplement_molecule_data().
            All transitions in the dictionary will be included in the model.
        bg_temp : float, optional
            Assumed background temperature (K), by default 2.7
        Beff : float, optional
            Beam efficiency, by default 1.0. The predicted spectrum is scaled by Beff/Feff.
        Feff : float, optional
            Forward efficiency, by default 1.0. The predicted spectrum is scaled by Beff/Feff.
        """
        # Initialize BaseModel
        super().__init__(*args, **kwargs)

        # Save inputs
        self.mol_data = mol_data
        self.bg_temp = bg_temp
        self.Beff = Beff
        self.Feff = Feff

        # Add transitions and states to model
        coords = {
            "transition": self.mol_data["freq"],
            "state": self.mol_data["states"]["state"],
        }
        self.model.add_coords(coords=coords)

        # Select features used for posterior clustering
        self._cluster_features += [
            "fwhm2",
            "velocity",
        ]

        # Define TeX representation of each parameter
        self.var_name_map.update(
            {
                "log10_Ntot": r"$\log_{10} N_{\rm tot}$ (cm$^{-2}$)",
                "fwhm2": r"$\Delta V^2$ (km$^{2}$ s$^{-2}$)",
                "velocity": r"$V_{\rm LSR}$ (km s$^{-1}$)",
                "log10_Tex_CTEX": r"$\log_{10} T_{\rm ex, CTEX}$ (K)",
                "Tex": r"$T_{\rm ex}$ (K)",
                "CTEX_sigma": r"$\sigma_{\rm CTEX}$",
                "tau": r"$\tau$ (MHz)",
                "tau_total": r"$\tau_{\rm tot}$ (MHz)",
                "TR_tau": r"$T_R \tau$ (K MHz)",
                "CTEX_weights": r"$w_{\rm CTEX}$",
                "weights": r"$w$",
            }
        )
        utils.relabel_data_keys(self.var_name_map, self.data.keys())
        for key in self.data.keys():
            self.var_name_map[f"noise_{key}"] = (
                r"$\sigma_{\rm " + utils.species_tex(key) + r"}$"
            )

    def add_priors(
        self,
        prior_log10_Ntot: Iterable[float] = [14.0, 0.5],
        prior_fwhm2: float = 1.0,
        prior_velocity: Iterable[float] = [-10.0, 10.0],
        prior_log10_Tex_CTEX: Iterable[float] = [0.75, 0.1],
        assume_CTEX: bool = True,
        prior_CTEX_sigma: float = 0.1,
        CTEX_centering: float = 0.0,
        **kwargs,
    ):
        """Add priors and deterministics to the model

        Parameters
        ----------
        prior_log10_Ntot : Iterable[float], optional
            Prior distribution on log10 total column density (cm-2) over the modeled states,
            by default [14.0, 0.5], where
            log10_Ntot ~ Normal(mu=prior[0], sigma=prior[1])
        prior_fwhm2 : float, optional
            Prior distribution on FWHM^2  (km2 s-2), by default 1.0, where
            fwhm2 ~ prior * ChiSquared(nu=1)
            i.e., half-normal on FWHM
        prior_velocity : Iterable[float], optional
            Prior distribution on centroid velocity (km s-1), by default [-10.0, 10.0], where
            velocity_norm ~ Beta(alpha=2.0, beta=2.0)
            velocity ~ prior[0] + (prior[1] - prior[0]) * velocity_norm
        prior_log10_Tex_CTEX : Iterable[float], optional
            Prior distribution on log10 CTEX excitation temperature (K), by default [0.75, 0.1], where
            log10_Tex_CTEX ~ Normal(mu=prior[0], sigma=prior[1])
        assume_CTEX : bool, optional
            Assume that every transition has the same excitation temperature, by default True.
        prior_CTEX_sigma : float, optional
            Prior distribution on statistical weight deviation from CTEX, by default 0.1, where
            CTEX_sigma ~ Exponential(scale=prior)
            log_odds ~ Normal(mu=0, sigma=1)
            stat_weights ~ softmax(CTEX_stat_weights + CTEX_sigma/sqrt(len(states)) * log_odds)
            where CTEX_stat_weights are derived from Tex.
        CTEX_centering : float, optional
            Centering of the deviations from CTEX, between 0 and 1, by default 0.0.
            It changes the coordinates that the sampler moves in, not the prior
            (see `utils.add_CTEX_log_weights`).
            0 (non-centered; `CTEX_log_odds` are standard normal log odds) is best when the data
            constrain the statistical weights poorly (optically thin or nearly CTEX), and 1 (centered;
            `CTEX_log_odds` are the log statistical weights, in zero-sum coordinates) is best when the data constrain them
            well (optically thick with strong anomalies). Only used if CTEX is not assumed.
        **kwargs : Additional keyword arguments passed to `add_baseline_priors`
        """

        # add polynomial baseline priors
        super().add_baseline_priors(**kwargs)

        with self.model:
            # total column density over the modeled states (cm-2; shape: clouds)
            log10_Ntot_norm = pm.Normal(
                "log10_Ntot_norm", mu=0.0, sigma=1.0, dims="cloud"
            )
            log10_Ntot = pm.Deterministic(
                "log10_Ntot",
                prior_log10_Ntot[0] + prior_log10_Ntot[1] * log10_Ntot_norm,
                dims="cloud",
            )
            Ntot = pt.power(10.0, log10_Ntot)

            # FWHM^2 (km2 s-2; shape: clouds)
            fwhm2_norm = pm.ChiSquared("fwhm2_norm", nu=1, dims="cloud")
            _ = pm.Deterministic("fwhm2", prior_fwhm2 * fwhm2_norm, dims="cloud")

            # Velocity (km/s; shape: clouds)
            velocity_norm = pm.Beta("velocity_norm", alpha=2.0, beta=2.0, dims="cloud")
            _ = pm.Deterministic(
                "velocity",
                prior_velocity[0]
                + (prior_velocity[1] - prior_velocity[0]) * velocity_norm,
                dims="cloud",
            )

            # Upper->lower excitation temperature (K; shape: clouds)
            log10_Tex_CTEX_norm = pm.Normal(
                "log10_Tex_CTEX_norm", mu=0.0, sigma=1.0, dims="cloud"
            )
            log10_Tex_CTEX = pm.Deterministic(
                "log10_Tex_CTEX",
                prior_log10_Tex_CTEX[0] + prior_log10_Tex_CTEX[1] * log10_Tex_CTEX_norm,
                dims="cloud",
            )

            # CTEX statistical weights (shape: clouds, states)
            CTEX_weights = physics.calc_stat_weight(
                self.mol_data["states"]["deg"][None, :],
                self.mol_data["states"]["E"][None, :],
                10.0 ** log10_Tex_CTEX[:, None],
            )
            CTEX_weights = CTEX_weights / pt.sum(CTEX_weights, axis=1, keepdims=True)
            CTEX_weights = pm.Deterministic(
                "CTEX_weights",
                CTEX_weights,
                dims=["cloud", "state"],
            )

            if assume_CTEX:
                # constant across transitions (K; shape: clouds)
                _ = pm.Deterministic("Tex", 10.0**log10_Tex_CTEX, dims="cloud")

                # State column densities (cm-2; shape: clouds, states)
                N_state = Ntot[:, None] * CTEX_weights

                # Upper state column densities (cm-2; shape: transitions, clouds)
                Nu = pt.stack([N_state[:, idx] for idx in self.mol_data["state_u_idx"]])
                Nl = pt.stack([N_state[:, idx] for idx in self.mol_data["state_l_idx"]])
            else:
                # CTEX sigma (shape: clouds)
                CTEX_sigma = pm.Exponential(
                    "CTEX_sigma",
                    scale=prior_CTEX_sigma,
                    dims="cloud",
                )

                # deviations from CTEX (log statistical weights; shape: clouds, states)
                log_weights = utils.add_CTEX_log_weights(
                    "CTEX_log_odds",
                    CTEX_weights,
                    CTEX_sigma,
                    len(self.mol_data["states"]["state"]),
                    ["cloud", "state"],
                    centering=CTEX_centering,
                )

                # State weights (shape: cloud, state)
                weights = pm.Deterministic(
                    "weights",
                    pt.special.softmax(log_weights, axis=1),
                    dims=["cloud", "state"],
                )

                # State column densities (cm-2; shape: clouds, states)
                N_state = Ntot[:, None] * weights

                # Upper state column densities (cm-2; shape: transitions, clouds)
                Nu = pt.stack([N_state[:, idx] for idx in self.mol_data["state_u_idx"]])
                Nl = pt.stack([N_state[:, idx] for idx in self.mol_data["state_l_idx"]])

                # Boltzmann factor (shape: transition, cloud)
                boltz_factor = (
                    Nu
                    * self.mol_data["Gl"][:, None]
                    / (Nl * self.mol_data["Gu"][:, None])
                )

                # Excitation temperature (shape: transition, cloud)
                _ = pm.Deterministic(
                    "Tex",
                    physics.calc_Tex(self.mol_data["freq"][:, None], boltz_factor),
                    dims=["transition", "cloud"],
                )

            # Optical depth (MHz; shape: transitions, clouds)
            tau = pm.Deterministic(
                "tau",
                physics.calc_optical_depth(
                    self.mol_data["freq"][:, None],
                    self.mol_data["Gl"][:, None],
                    self.mol_data["Gu"][:, None],
                    Nl,
                    Nu,
                    self.mol_data["Aul"][:, None],
                ),
                dims=["transition", "cloud"],
            )

            # Total optical depth (MHz; shape: clouds)
            _ = pm.Deterministic("tau_total", pt.sum(tau, axis=0), dims="cloud")

            # Radiation temperature x optical depth (K MHz; shape: transitions, clouds)
            _ = pm.Deterministic(
                "TR_tau",
                physics.calc_TR_tau(
                    self.mol_data["freq"][:, None], Nu, self.mol_data["Aul"][:, None]
                ),
                dims=["transition", "cloud"],
            )

    def add_likelihood(self):
        """Add likelihood to the model."""
        # Predict baseline models
        baseline_models, ripple_models = self.predict_baseline()

        # Predict all spectra
        for label, dataset in self.data.items():
            # Line profile spectra (MHz-1; shape: spectral, transitions, clouds)
            line_profile = physics.calc_line_profile(
                self.mol_data,
                dataset.spectral,
                self.model["velocity"],
                pt.sqrt(self.model["fwhm2"]),
            )

            # Radiative transfer (shape: spectral)
            predicted_line = (
                self.Beff
                / self.Feff
                * physics.radiative_transfer(
                    dataset.spectral,
                    self.model["tau"][None, :, :] * line_profile,
                    self.model["TR_tau"][None, :, :] * line_profile,
                    self.bg_temp,
                )
            )

            # Add baseline models
            predicted = predicted_line + baseline_models[label]
            if self.ripples:
                predicted_ripples = predicted + ripple_models[label]

                with self.model:
                    # Evaluate likelihood
                    like = pm.Normal.dist(
                        mu=predicted,
                        sigma=dataset.noise,
                    )
                    ripples_like = pm.Normal.dist(
                        mu=predicted_ripples,
                        sigma=dataset.noise,
                    )
                    _ = pm.Mixture(
                        label,
                        w=self.model[f"ripple_{label}_weight"],
                        comp_dists=[like, ripples_like],
                        observed=dataset.brightness,
                    )
            else:
                with self.model:
                    _ = pm.Normal(
                        label,
                        mu=predicted,
                        sigma=dataset.noise,
                        observed=dataset.brightness,
                    )
