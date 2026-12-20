# bayes_hfs <!-- omit in toc -->

![publish](https://github.com/tvwenger/bayes_hfs/actions/workflows/publish.yml/badge.svg)
![tests](https://github.com/tvwenger/bayes_hfs/actions/workflows/tests.yml/badge.svg)
[![Documentation Status](https://readthedocs.org/projects/bayes-hfs/badge/?version=latest)](https://bayes-hfs.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/gh/tvwenger/bayes_hfs/graph/badge.svg?token=hwSV0QwQIa)](https://codecov.io/gh/tvwenger/bayes_hfs)

A Bayesian Molecular Hyperfine Spectroscopy Model

`bayes_hfs` implements a probabilistic model to infer the physics of the interstellar medium from molecular hyperfine spectroscopy observations.

This replaces a similar model tuned for CN and $^{13}$CN hyperfine spectroscopy observations called [`bayes_cn_hfs`](https://github.com/tvwenger/bayes_cn_hfs). `bayes_hfs` aims to be a more general purpose model.

- [Installation](#installation)
  - [Basic Installation](#basic-installation)
  - [Development Installation](#development-installation)
- [Notes on Physics \& Radiative Transfer](#notes-on-physics--radiative-transfer)
- [Models](#models)
  - [Model Notes](#model-notes)
  - [`HFSModel`](#hfsmodel)
  - [`HFSRatioModel`](#hfsratiomodel)
- [Syntax \& Examples](#syntax--examples)
- [Issues and Contributing](#issues-and-contributing)
- [License and Copyright](#license-and-copyright)


# Installation

## Basic Installation

Install with `pip` in a `conda` virtual environment:
```
mamba create -n bayes_hfs -c conda-forge "python=3.14" "pymc>=6" "rust>=1.89" graphviz pip
mamba activate bayes_hfs
pip install "nutpie @ git+https://github.com/tvwenger/nutpie.git@ae0b842da4d3aee8b840b76c30a722688a096e17"
pip install bayes_hfs
```

`bayes_hfs` is built on [`bayes_spec`](https://github.com/tvwenger/bayes_spec), which uses features of [`nutpie`](https://github.com/pymc-devs/nutpie) that are not yet released, so `nutpie` must be built from source. This requires the Rust toolchain (installed above), a C/C++ compiler, `clang`/`libclang`, and `cmake`. Install the latter with your system package manager:
- Debian/Ubuntu: `sudo apt install build-essential clang libclang-dev cmake`
- macOS: `xcode-select --install` (compilers and `libclang`) and `brew install cmake`

The build takes several minutes. If it fails with `Unable to find libclang`, set `LIBCLANG_PATH` to the directory that contains `libclang` (e.g., `export LIBCLANG_PATH=/usr/lib/llvm-18/lib`) and try again. Once a new version of `nutpie` is released, the `pip install nutpie` step will no longer be necessary. The `graphviz` package provides the Graphviz programs used to visualize models with `model.graph()`.

`bayes_hfs` requires Python 3.12 or later and `bayes_spec` version 2.1 or later, which requires `pymc` version 6 or later and `arviz` version 1.1 or later. Posterior samples (e.g., `model.trace`) are [`xarray.DataTree`](https://docs.xarray.dev/en/stable/user-guide/hierarchical-data.html) objects. If you need the older `pymc` 5 / `arviz` 0.x stack, install `bayes_hfs<2`.

## Development Installation

Alternatively, download and unpack the [latest release](https://github.com/tvwenger/bayes_hfs/releases/latest), or [fork the repository](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo) and contribute to the development of `bayes_hfs`!

Install in a `conda` virtual environment:
```
cd /path/to/bayes_hfs
mamba env create -f environment.yml
mamba activate bayes_hfs-dev
# or, if you would like to use CUDA (nvidia GPU) samplers:
# mamba env create -f environment-cuda.yml
# mamba activate bayes_hfs-dev-cuda
# build nutpie from source (takes several minutes)
pip install -r requirements-dev.txt
pip install -e .
```

`environment.yml` includes the Rust toolchain needed to build `nutpie` from source. You also need a C/C++ compiler, `clang`/`libclang`, and `cmake` from your system package manager (see [Basic Installation](#basic-installation)).

# Notes on Physics & Radiative Transfer

All models in `bayes_hfs` apply the same physics and equations of radiative transfer.

The transition optical depth and source function are taken from [Mangum & Shirley (2015) section 2 and 3](https://ui.adsabs.harvard.edu/abs/2015PASP..127..266M/abstract).

The radiative transfer is calculated explicitly assuming an off-source background temperature `bg_temp` (see below) similar to [Mangum & Shirley (2015) equation 23](https://ui.adsabs.harvard.edu/abs/2015PASP..127..266M/abstract). By default, the clouds are ordered from *nearest* to *farthest*, so optical depth effects (i.e., self-absorption) may be present. Within each cloud, the optical depths and emission of all transitions are summed before evaluating the radiative transfer, so overlapping (blended) hyperfine components absorb each other's emission. We do not assume the Rayleigh-Jeans limit; the source radiation temperature is predicted explicitly and can account for observation effects, i.e., the models can predict brightness temperature ($T_B$) or corrected antenna temperature ($T_A^*$). The predicted spectra are scaled by `Beff/Feff`, so the default values (`Beff = Feff = 1.0`) predict $T_B$.

Non-constant excitation temperature (CTEX) effects are modeled by considering the column densities of all states and self-consistently solving for the excitation temperature of each transition.

For the `HFSRatioModel`, we can either assume or not assume CTEX for either species. If both species do not assume CTEX, then the `CTEX_sigma` hyperparameter is shared between species.

Notably, since these are *forward models*, we do not make assumptions regarding the optical depth or the Rayleigh-Jeans limit. These effects, and the subsequent degeneracies and biases, are *predicted* by the model and thus *captured* in the inference. 

# Models

The models provided by `bayes_hfs` are implemented in the [`bayes_spec`](https://github.com/tvwenger/bayes_spec) framework. `bayes_spec` assumes that the source of spectral line emission can be decomposed into a series of "clouds", each of which is defined by a set of model parameters. Here we define the models available in `bayes_hfs`.

## Model Notes

The total column density, `log10_Ntot`, is the total column density over **only the modeled states**, i.e., the upper and lower states of the transitions included in the molecular data. It is *not* the total column density of the molecule, which also includes the molecules in all other states. For example, if you model the CN $N=1-0$ transitions, then `log10_Ntot` is the column density in the $N=0$ and $N=1$ states. To estimate the total column density of the molecule, multiply by the ratio of the full partition function to the partition function of the modeled states, assuming that the other states are populated at the same excitation temperature. Similarly, the `ratio` in `HFSRatioModel` is the ratio of the column densities over the modeled states of each species.

Hyperfine anomalies are treated as deviations from the LTE populations of each state. The value passed to `prior_log10_Tex_CTEX` sets the CTEX statistical weights, `CTEX_weights`. Deviations from these weights are modeled as a logistic normal distribution with a scale `CTEX_sigma / sqrt(number of states)`. A small `CTEX_sigma` implies a large concentration around `CTEX_weights`. By default, the deviations are sampled as standard normal log odds (a non-centered parameterization), which suits statistical weights that the data constrain poorly (e.g., optically thin lines). When the data constrain the weights well (e.g., optically thick lines with strong anomalies), sampling the log statistical weights directly (a centered parameterization, in coordinates that sum to zero, since the statistical weights do not depend on a constant added to every log weight) can mix much faster: pass `CTEX_centering=1` (`HFSModel`) or `CTEX_centering1`/`CTEX_centering2` (`HFSRatioModel`) to `add_priors`. Values between 0 and 1 give a partially centered parameterization. The prior is the same for any centering.

Without the CTEX assumption, population inversions (masers) are allowed. The optical depth of an inverted transition is negative, and its excitation temperature and radiation temperature diverge as the level populations approach inversion. We therefore evaluate the radiative transfer using the product of the radiation temperature and the optical depth, $T_R \tau = (h\nu/k) c^2 A_{ul} N_u / (8\pi\nu^2)$, which is finite for all level populations.

## `HFSModel`

The basic model is `HFSModel`, a general purpose model for modelling molecular hyperfine spectroscopic observations. The model assumes that the emission can be explained by the radiative transfer of emission through a series of isothermal, homogeneous clouds as well as a polynomial and rippling spectral baseline. The following diagram demonstrates the relationship between the free parameters (empty ellipses), deterministic quantities (rectangles), model predictions (filled ellipses), and observations (filled, round rectangles). Many of the parameters are internally normalized (and thus have names like `_norm`). The subsequent tables describe the model parameters in more detail.

![hfs model graph](docs/source/notebooks/hfs_model.png)

| Cloud Parameter<br>`variable` | Parameter                                              | Units      | Prior, where<br>($p_0, p_1, \dots$) = `prior_{variable}`                  | Default<br>`prior_{variable}` |
| :---------------------------- | :----------------------------------------------------- | :--------- | :------------------------------------------------------------------------ | :---------------------------- |
| `log10_Ntot`                  | Total column density over the modeled states           | `cm-2`     | $\log_{10}N_{\rm tot} \sim {\rm Normal}(\mu=p_0, \sigma=p_1)$            | `[14.0, 0.5]`                 |
| `fwhm2`                       | Square FWHM line width                                 | `km2 s-2`  | $\Delta V^2 \sim p\,{\rm ChiSquared}(\nu=1)$                             | `1.0`                         |
| `velocity`                    | Velocity (same reference frame as data)                | `km s-1`   | $V \sim p_0 + (p_1 - p_0) {\rm Beta}(\alpha=2, \beta=2)$                 | `[-10.0, 10.0]`               |
| `log10_Tex_CTEX`              | CTEX excitation temperature                            | `K`        | $\log_{10}T_{\rm ex, CTEX} \sim {\rm Normal}(\mu=p_0, \sigma=p_1)$       | `[0.75, 0.1]`                 |
| `CTEX_sigma`                  | Scale of statistical weight deviations from CTEX       | ``         | $\sigma_{\rm CTEX} \sim {\rm Exponential}({\rm scale}=p)$                | `0.1`                         |

The `CTEX_sigma` parameter is only relevant when `assume_CTEX` is `False`. Otherwise, all transitions are assumed to have the same excitation temperature.

## `HFSRatioModel`

`bayes_hfs` also implements `HFSRatioModel`, a model to infer the column density ratio between two species under the assumption that they originate in the same slabs. Both species share the same `velocity`, `fwhm2`, and `log10_Tex_CTEX` in each cloud. Different assumptions about the excitation conditions can be made. The column density parameters are named after the species keys in `mol_keys` (e.g., `log10_Ntot_12CN`).

![hfs ratio model graph](docs/source/notebooks/hfs_ratio_model.png)

| Cloud Parameter<br>`variable` | Parameter                                                         | Units     | Prior, where<br>($p_0, p_1, \dots$) = `prior_{variable}`             | Default<br>`prior_{variable}` |
| :---------------------------- | :---------------------------------------------------------------- | :-------- | :------------------------------------------------------------------- | :---------------------------- |
| `log10_Ntot_{mol1}`           | Total column density over the modeled states of the first species | `cm-2`    | $\log_{10}N_{\rm tot, 1} \sim {\rm Normal}(\mu=p_0, \sigma=p_1)$      | `[14.0, 0.5]`                 |
| `ratio`                       | Column density ratio of second to first species                   | ``        | $N_{\rm tot, 2}/N_{\rm tot, 1} \sim {\rm HalfNormal}(\sigma=p)$       | `0.1`                         |
| `fwhm2`                       | Square FWHM line width                                            | `km2 s-2` | $\Delta V^2 \sim p\,{\rm ChiSquared}(\nu=1)$                        | `1.0`                         |
| `velocity`                    | Velocity (same reference frame as data)                           | `km s-1`  | $V \sim p_0 + (p_1 - p_0) {\rm Beta}(\alpha=2, \beta=2)$            | `[-10.0, 10.0]`               |
| `log10_Tex_CTEX`              | CTEX excitation temperature                                       | `K`       | $\log_{10}T_{\rm ex, CTEX} \sim {\rm Normal}(\mu=p_0, \sigma=p_1)$  | `[1.0, 0.5]`                  |
| `CTEX_sigma`                  | Scale of statistical weight deviations from CTEX                  | ``        | $\sigma_{\rm CTEX} \sim {\rm Exponential}({\rm scale}=p)$           | `0.1`                         |

The `CTEX_sigma` parameter is only relevant when either `assume_CTEX1` is `False` or `assume_CTEX2` is `False`. If they are both `False`, then the statistical weights of both species are assumed to be drawn from the same distribution.

# Syntax & Examples

See the various tutorial notebooks under [docs/source/notebooks](https://github.com/tvwenger/bayes_hfs/tree/main/docs/source/notebooks). Tutorials and the full API are available here: https://bayes-hfs.readthedocs.io.

# Issues and Contributing

Anyone is welcome to submit issues or contribute to the development
of this software via [Github](https://github.com/tvwenger/bayes_hfs).

# License and Copyright

Copyright(C) 2024-2026 by Trey V. Wenger

This code is licensed under MIT license (see LICENSE for details)
