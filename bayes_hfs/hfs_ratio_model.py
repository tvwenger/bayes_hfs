"""
hfs_ratio_model.py
HFSRatioModel definition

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


class HFSRatioModel(BaseModel):
    """Definition of the HFSRatioModel."""

    def __init__(
        self,
        mol1_data: dict,
        mol2_data: dict,
        mol_keys: dict,
        *args,
        bg_temp: float = 2.7,
        Beff: float = 1.0,
        Feff: float = 1.0,
        **kwargs,
    ):
        """Initialize a new HFSRatioModel instance

        Parameters
        ----------
        mol1_data : dict
            Molecular data dictionary in the format returned by utils.supplement_molecule_data()
            for the first species. All transitions in the dictionary will be included in the model.
        mol2_data : dict
            Molecular data dictionary in the format returned by utils.supplement_molecule_data()
            for the second species. All transitions in the dictionary will be included in the model.
        mol_keys : dict
            Keys are the species names, values are iterables of the SpecData keys associated with each species.
            The order is important: the first key must be associated with mol1_data, and the second with mol2_data.
            e.g., {"12CN": ["12CN-1", "12CN-2"], "13CN": ["13CN-1", "13CN-2"]}
        bg_temp : float, optional
            Assumed background temperature (K), by default 2.7
        Beff : float, optional
            Beam efficiency, by default 1.0. The predicted spectra are scaled by Beff/Feff.
        Feff : float, optional
            Forward efficiency, by default 1.0. The predicted spectra are scaled by Beff/Feff.

        Raises
        ------
        ValueError
            If mol_keys does not have two species, or if a SpecData key is not in mol_keys
        """
        # Initialize BaseModel
        super().__init__(*args, **kwargs)

        # Check that every dataset is associated with one of the two species
        if len(mol_keys) != 2:
            raise ValueError("mol_keys must have exactly two species")
        for label in self.data.keys():
            if not any(label in labels for labels in mol_keys.values()):
                raise ValueError(f"SpecData key {label} not in mol_keys")

        # Save inputs
        self.mol1_data = mol1_data
        self.mol2_data = mol2_data
        self.mol_keys = mol_keys
        self.mol1 = list(self.mol_keys.keys())[0]
        self.mol2 = list(self.mol_keys.keys())[1]
        self.bg_temp = bg_temp
        self.Beff = Beff
        self.Feff = Feff

        # Add transitions and states to model
        coords = {
            f"transition_{self.mol1}": self.mol1_data["freq"],
            f"state_{self.mol1}": self.mol1_data["states"]["state"],
            f"transition_{self.mol2}": self.mol2_data["freq"],
            f"state_{self.mol2}": self.mol2_data["states"]["state"],
        }
        self.model.add_coords(coords=coords)

        # Select features used for posterior clustering
        self._cluster_features += [
            "fwhm2",
            "velocity",
        ]

        # Define TeX representation of each parameter
        tex1 = utils.species_tex(self.mol1)
        tex2 = utils.species_tex(self.mol2)
        self.var_name_map.update(
            {
                "fwhm2": r"$\Delta V^2$ (km$^{2}$ s$^{-2}$)",
                "velocity": r"$V_{\rm LSR}$ (km s$^{-1}$)",
                "log10_Tex_CTEX": r"$\log_{10} T_{\rm ex, CTEX}$ (K)",
                "CTEX_sigma": r"$\sigma_{\rm CTEX}$",
                "ratio": r"$N_{\rm tot, " + tex2 + r"}/N_{\rm tot, " + tex1 + r"}$",
            }
        )
        for mol, tex in zip([self.mol1, self.mol2], [tex1, tex2]):
            self.var_name_map.update(
                {
                    f"log10_Ntot_{mol}": r"$\log_{10} N_{\rm tot, "
                    + tex
                    + r"}$ (cm$^{-2}$)",
                    f"Tex_{mol}": r"$T_{\rm ex, " + tex + r"}$ (K)",
                    f"CTEX_weights_{mol}": r"$w_{\rm CTEX, " + tex + r"}$",
                    f"weights_{mol}": r"$w_{\rm " + tex + r"}$",
                    f"tau_{mol}": r"$\tau_{\rm " + tex + r"}$ (MHz)",
                    f"tau_total_{mol}": r"$\tau_{\rm tot, " + tex + r"}$ (MHz)",
                    f"TR_tau_{mol}": r"$T_{R, \rm "
                    + tex
                    + r"} \tau_{\rm "
                    + tex
                    + r"}$ (K MHz)",
                }
            )
        utils.relabel_data_keys(self.var_name_map, self.data.keys())
        for key in self.data.keys():
            self.var_name_map[f"noise_{key}"] = (
                r"$\sigma_{\rm " + utils.species_tex(key) + r"}$"
            )

    def add_priors(
        self,
        prior_log10_Ntot1: Iterable[float] = [14.0, 0.5],
        prior_ratio: float = 0.1,
        prior_fwhm2: float = 1.0,
        prior_velocity: Iterable[float] = [-10.0, 10.0],
        prior_log10_Tex_CTEX: Iterable[float] = [1.0, 0.5],
        assume_CTEX1: bool = True,
        assume_CTEX2: bool = True,
        prior_CTEX_sigma: float = 0.1,
        CTEX_centering1: float = 0.0,
        CTEX_centering2: float = 0.0,
        **kwargs,
    ):
        """Add priors and deterministics to the model

        Parameters
        ----------
        prior_log10_Ntot1 : Iterable[float], optional
            Prior distribution on log10 total column density (cm-2) over the modeled states
            of the first species, by default [14.0, 0.5], where
            log10_Ntot1 ~ Normal(mu=prior[0], sigma=prior[1])
        prior_ratio : float, optional
            Prior distribution on the column density ratio Ntot2/Ntot1 over the modeled
            states, by default 0.1, where
            ratio ~ HalfNormal(sigma=prior)
        prior_fwhm2 : float, optional
            Prior distribution on FWHM^2  (km2 s-2), by default 1.0, where
            fwhm2 ~ prior * ChiSquared(nu=1)
            i.e., half-normal on FWHM
        prior_velocity : Iterable[float], optional
            Prior distribution on centroid velocity (km s-1), by default [-10.0, 10.0], where
            velocity_norm ~ Beta(alpha=2.0, beta=2.0)
            velocity ~ prior[0] + (prior[1] - prior[0]) * velocity_norm
        prior_log10_Tex_CTEX : Iterable[float], optional
            Prior distribution on log10 CTEX excitation temperature (K) of both species,
            by default [1.0, 0.5], where
            log10_Tex_CTEX ~ Normal(mu=prior[0], sigma=prior[1])
        assume_CTEX1 : bool, optional
            Assume that every transition of the first species has the same excitation temperature, by default True.
        assume_CTEX2 : bool, optional
            Assume that every transition of the second species has the same excitation temperature, by default True.
        prior_CTEX_sigma : float, optional
            Prior distribution on statistical weight deviation from CTEX, by default 0.1, where
            CTEX_sigma ~ Exponential(scale=prior)
            log_odds ~ Normal(mu=0, sigma=1)
            stat_weights ~ softmax(CTEX_stat_weights + CTEX_sigma/sqrt(len(states)) * log_odds)
            where CTEX_stat_weights are derived from Tex.
        CTEX_centering1 : float, optional
            Centering of the deviations from CTEX of the first species, between 0 and 1, by default 0.0.
            It changes the coordinates that the sampler moves in, not the prior
            (see `utils.add_CTEX_log_weights`).
            0 (non-centered; `CTEX_log_odds_{mol1}` are standard normal log odds) is best when the data
            constrain the statistical weights poorly (optically thin or nearly CTEX), and 1 (centered;
            `CTEX_log_odds_{mol1}` are the log statistical weights, in zero-sum coordinates) is best when the data constrain them
            well (optically thick with strong anomalies). Only used if CTEX is not assumed.
        CTEX_centering2 : float, optional
            Centering of the deviations from CTEX of the second species, between 0 and 1, by default 0.0.
            It changes the coordinates that the sampler moves in, not the prior
            (see `utils.add_CTEX_log_weights`).
            0 (non-centered; `CTEX_log_odds_{mol2}` are standard normal log odds) is best when the data
            constrain the statistical weights poorly (optically thin or nearly CTEX), and 1 (centered;
            `CTEX_log_odds_{mol2}` are the log statistical weights, in zero-sum coordinates) is best when the data constrain them
            well (optically thick with strong anomalies). Only used if CTEX is not assumed.
        **kwargs : Additional keyword arguments passed to `add_baseline_priors`

        """

        # add polynomial baseline priors
        super().add_baseline_priors(**kwargs)

        with self.model:
            # total column density of the first species over the modeled states
            # (cm-2; shape: clouds)
            log10_Ntot1_norm = pm.Normal(
                f"log10_Ntot_{self.mol1}_norm", mu=0.0, sigma=1.0, dims="cloud"
            )
            log10_Ntot1 = pm.Deterministic(
                f"log10_Ntot_{self.mol1}",
                prior_log10_Ntot1[0] + prior_log10_Ntot1[1] * log10_Ntot1_norm,
                dims="cloud",
            )
            Ntot1 = pt.power(10.0, log10_Ntot1)

            # column density ratio (shape: clouds)
            ratio_norm = pm.HalfNormal("ratio_norm", sigma=1.0, dims="cloud")
            ratio = pm.Deterministic("ratio", prior_ratio * ratio_norm, dims="cloud")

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

            # Total column density of the second species over the modeled states
            # (cm-2; shape: clouds)
            Ntot2 = ratio * Ntot1
            _ = pm.Deterministic(
                f"log10_Ntot_{self.mol2}", pt.log10(Ntot2), dims="cloud"
            )

            # CTEX variance (inverse concentration) (shape: clouds)
            if not (assume_CTEX1 and assume_CTEX2):
                # CTEX sigma (shape: clouds)
                CTEX_sigma = pm.Exponential(
                    "CTEX_sigma",
                    scale=prior_CTEX_sigma,
                    dims="cloud",
                )

            # CTEX statistical weights (shape: clouds, states)
            CTEX_weights_mol1 = physics.calc_stat_weight(
                self.mol1_data["states"]["deg"][None, :],
                self.mol1_data["states"]["E"][None, :],
                10.0 ** log10_Tex_CTEX[:, None],
            )
            CTEX_weights_mol1 = CTEX_weights_mol1 / pt.sum(
                CTEX_weights_mol1, axis=1, keepdims=True
            )
            CTEX_weights_mol1 = pm.Deterministic(
                f"CTEX_weights_{self.mol1}",
                CTEX_weights_mol1,
                dims=["cloud", f"state_{self.mol1}"],
            )

            if assume_CTEX1:
                # Excitation temperature (K, shape: clouds)
                _ = pm.Deterministic(
                    f"Tex_{self.mol1}", 10.0**log10_Tex_CTEX, dims="cloud"
                )

                # State column densities (cm-2; shape: clouds, states)
                N_state_mol1 = Ntot1[:, None] * CTEX_weights_mol1

                # Upper state column densities (cm-2; shape: transitions, clouds)
                Nu_mol1 = pt.stack(
                    [N_state_mol1[:, idx] for idx in self.mol1_data["state_u_idx"]]
                )
                Nl_mol1 = pt.stack(
                    [N_state_mol1[:, idx] for idx in self.mol1_data["state_l_idx"]]
                )
            else:
                # deviations from CTEX (log statistical weights; shape: clouds, states)
                log_weights_mol1 = utils.add_CTEX_log_weights(
                    f"CTEX_log_odds_{self.mol1}",
                    CTEX_weights_mol1,
                    CTEX_sigma,
                    len(self.mol1_data["states"]["state"]),
                    ["cloud", f"state_{self.mol1}"],
                    centering=CTEX_centering1,
                )

                # State weights (shape: cloud, state)
                weights_mol1 = pm.Deterministic(
                    f"weights_{self.mol1}",
                    pt.special.softmax(log_weights_mol1, axis=1),
                    dims=["cloud", f"state_{self.mol1}"],
                )

                # State column densities (cm-2; shape: clouds, states)
                N_state_mol1 = Ntot1[:, None] * weights_mol1

                # Upper state column densities (cm-2; shape: transitions, clouds)
                Nu_mol1 = pt.stack(
                    [N_state_mol1[:, idx] for idx in self.mol1_data["state_u_idx"]]
                )
                Nl_mol1 = pt.stack(
                    [N_state_mol1[:, idx] for idx in self.mol1_data["state_l_idx"]]
                )

                # Boltzmann factor (shape: transition, cloud)
                boltz_factor_mol1 = (
                    pt.stack(
                        [weights_mol1[:, idx] for idx in self.mol1_data["state_u_idx"]]
                    )
                    * self.mol1_data["Gl"][:, None]
                    / (
                        pt.stack(
                            [
                                weights_mol1[:, idx]
                                for idx in self.mol1_data["state_l_idx"]
                            ]
                        )
                        * self.mol1_data["Gu"][:, None]
                    )
                )

                # Excitation temperature (shape: transition, cloud)
                _ = pm.Deterministic(
                    f"Tex_{self.mol1}",
                    physics.calc_Tex(
                        self.mol1_data["freq"][:, None], boltz_factor_mol1
                    ),
                    dims=[f"transition_{self.mol1}", "cloud"],
                )

            # Optical depth (MHz; shape: transitions, clouds)
            tau_mol1 = pm.Deterministic(
                f"tau_{self.mol1}",
                physics.calc_optical_depth(
                    self.mol1_data["freq"][:, None],
                    self.mol1_data["Gl"][:, None],
                    self.mol1_data["Gu"][:, None],
                    Nl_mol1,
                    Nu_mol1,
                    self.mol1_data["Aul"][:, None],
                ),
                dims=[f"transition_{self.mol1}", "cloud"],
            )

            # Total optical depth (MHz; shape: clouds)
            _ = pm.Deterministic(
                f"tau_total_{self.mol1}", pt.sum(tau_mol1, axis=0), dims="cloud"
            )

            # Radiation temperature x optical depth (K MHz; shape: transitions, clouds)
            _ = pm.Deterministic(
                f"TR_tau_{self.mol1}",
                physics.calc_TR_tau(
                    self.mol1_data["freq"][:, None],
                    Nu_mol1,
                    self.mol1_data["Aul"][:, None],
                ),
                dims=[f"transition_{self.mol1}", "cloud"],
            )

            # CTEX statistical weights (shape: clouds, states)
            CTEX_weights_mol2 = physics.calc_stat_weight(
                self.mol2_data["states"]["deg"][None, :],
                self.mol2_data["states"]["E"][None, :],
                10.0 ** log10_Tex_CTEX[:, None],
            )
            CTEX_weights_mol2 = CTEX_weights_mol2 / pt.sum(
                CTEX_weights_mol2, axis=1, keepdims=True
            )
            CTEX_weights_mol2 = pm.Deterministic(
                f"CTEX_weights_{self.mol2}",
                CTEX_weights_mol2,
                dims=["cloud", f"state_{self.mol2}"],
            )

            if assume_CTEX2:
                # Excitation temperature (K, shape: clouds)
                _ = pm.Deterministic(
                    f"Tex_{self.mol2}", 10.0**log10_Tex_CTEX, dims="cloud"
                )

                # State column densities (cm-2; shape: clouds, states)
                N_state_mol2 = Ntot2[:, None] * CTEX_weights_mol2

                # Upper state column densities (cm-2; shape: transitions, clouds)
                Nu_mol2 = pt.stack(
                    [N_state_mol2[:, idx] for idx in self.mol2_data["state_u_idx"]]
                )
                Nl_mol2 = pt.stack(
                    [N_state_mol2[:, idx] for idx in self.mol2_data["state_l_idx"]]
                )
            else:
                # deviations from CTEX (log statistical weights; shape: clouds, states)
                log_weights_mol2 = utils.add_CTEX_log_weights(
                    f"CTEX_log_odds_{self.mol2}",
                    CTEX_weights_mol2,
                    CTEX_sigma,
                    len(self.mol2_data["states"]["state"]),
                    ["cloud", f"state_{self.mol2}"],
                    centering=CTEX_centering2,
                )

                # State weights (shape: cloud, state)
                weights_mol2 = pm.Deterministic(
                    f"weights_{self.mol2}",
                    pt.special.softmax(log_weights_mol2, axis=1),
                    dims=["cloud", f"state_{self.mol2}"],
                )

                # State column densities (cm-2; shape: clouds, states)
                N_state_mol2 = Ntot2[:, None] * weights_mol2

                # Upper state column densities (cm-2; shape: transitions, clouds)
                Nu_mol2 = pt.stack(
                    [N_state_mol2[:, idx] for idx in self.mol2_data["state_u_idx"]]
                )
                Nl_mol2 = pt.stack(
                    [N_state_mol2[:, idx] for idx in self.mol2_data["state_l_idx"]]
                )

                # Boltzmann factor (shape: transition, cloud)
                boltz_factor_mol2 = (
                    pt.stack(
                        [weights_mol2[:, idx] for idx in self.mol2_data["state_u_idx"]]
                    )
                    * self.mol2_data["Gl"][:, None]
                    / (
                        pt.stack(
                            [
                                weights_mol2[:, idx]
                                for idx in self.mol2_data["state_l_idx"]
                            ]
                        )
                        * self.mol2_data["Gu"][:, None]
                    )
                )

                # Excitation temperature (shape: transition, cloud)
                _ = pm.Deterministic(
                    f"Tex_{self.mol2}",
                    physics.calc_Tex(
                        self.mol2_data["freq"][:, None], boltz_factor_mol2
                    ),
                    dims=[f"transition_{self.mol2}", "cloud"],
                )

            # Optical depth (MHz; shape: transitions, clouds)
            tau_mol2 = pm.Deterministic(
                f"tau_{self.mol2}",
                physics.calc_optical_depth(
                    self.mol2_data["freq"][:, None],
                    self.mol2_data["Gl"][:, None],
                    self.mol2_data["Gu"][:, None],
                    Nl_mol2,
                    Nu_mol2,
                    self.mol2_data["Aul"][:, None],
                ),
                dims=[f"transition_{self.mol2}", "cloud"],
            )

            # Total optical depth (MHz; shape: clouds)
            _ = pm.Deterministic(
                f"tau_total_{self.mol2}", pt.sum(tau_mol2, axis=0), dims="cloud"
            )

            # Radiation temperature x optical depth (K MHz; shape: transitions, clouds)
            _ = pm.Deterministic(
                f"TR_tau_{self.mol2}",
                physics.calc_TR_tau(
                    self.mol2_data["freq"][:, None],
                    Nu_mol2,
                    self.mol2_data["Aul"][:, None],
                ),
                dims=[f"transition_{self.mol2}", "cloud"],
            )

    def add_likelihood(self):
        """Add likelihood to the model."""
        # Predict baseline models
        baseline_models, ripple_models = self.predict_baseline()

        # Predict all spectra
        for label, dataset in self.data.items():
            if label in self.mol_keys[self.mol1]:
                mol_data = self.mol1_data
                molecule = self.mol1
            elif label in self.mol_keys[self.mol2]:
                mol_data = self.mol2_data
                molecule = self.mol2
            else:  # pragma: no cover
                raise ValueError(f"Invalid dataset label: {label}")

            # Line profile spectra (MHz-1; shape: spectral, transitions, clouds)
            line_profile = physics.calc_line_profile(
                mol_data,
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
                    self.model[f"tau_{molecule}"][None, :, :] * line_profile,
                    self.model[f"TR_tau_{molecule}"][None, :, :] * line_profile,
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
