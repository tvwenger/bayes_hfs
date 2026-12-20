bayes_hfs
=========

``bayes_hfs`` implements two models for molecular hyperfine spectroscopy. The first is ``HFSModel``, which is a general purpose model.
The second is ``HFSRatioModel``, which predicts observations of two species in order to infer the column density ratio. ``bayes_hfs`` 
is written in the ``bayes_spec`` Bayesian modeling framework, which provides methods to fit these models to data using Monte Carlo Markov Chain techniques.

The column densities inferred by these models are the total column densities over **only the modeled states** (i.e., the upper and lower states of the
transitions included in the molecular data), not the total column density of the molecule. See the ``bayes_hfs`` README for more details.

Useful information can be found in the `bayes_hfs Github repository <https://github.com/tvwenger/bayes_hfs>`_, 
the `bayes_spec Github repository <https://github.com/tvwenger/bayes_spec>`_, and in the tutorials below.

============
Installation
============
.. code-block::

    conda create --name bayes_hfs -c conda-forge "python=3.14" "pymc>=6" "rust>=1.89" graphviz pip
    conda activate bayes_hfs
    pip install "nutpie @ git+https://github.com/tvwenger/nutpie.git@ae0b842da4d3aee8b840b76c30a722688a096e17"
    pip install bayes_hfs

``bayes_hfs`` is built on ``bayes_spec``, which uses features of `nutpie <https://github.com/pymc-devs/nutpie>`_ that are not yet released, so ``nutpie`` must be built from source. This requires the Rust toolchain (installed above), a C/C++ compiler, ``clang``/``libclang``, and ``cmake``. Install the latter with your system package manager:

* Debian/Ubuntu: ``sudo apt install build-essential clang libclang-dev cmake``
* macOS: ``xcode-select --install`` (compilers and ``libclang``) and ``brew install cmake``

The build takes several minutes. If it fails with ``Unable to find libclang``, set ``LIBCLANG_PATH`` to the directory that contains ``libclang`` (e.g., ``export LIBCLANG_PATH=/usr/lib/llvm-18/lib``) and try again. Once a new version of ``nutpie`` is released, the ``pip install nutpie`` step will no longer be necessary. The ``graphviz`` package provides the Graphviz programs used to visualize models with ``model.graph()``.

``bayes_hfs`` requires Python 3.12 or later and ``bayes_spec`` version 2.1 or later, which requires ``pymc`` version 6 or later and ``arviz`` version 1.1 or later. Posterior samples (e.g., ``model.trace``) are `xarray.DataTree <https://docs.xarray.dev/en/stable/user-guide/hierarchical-data.html>`_ objects. Groups are accessed like ``model.trace.posterior`` or ``model.trace["solution_0"]``, and ArviZ functions select a group with the ``group`` argument (e.g., ``arviz.summary(model.trace, group="solution_0")``). If you need the older ``pymc`` 5 / ``arviz`` 0.x stack, install ``bayes_hfs<2``.

.. toctree::
   :maxdepth: 2
   :caption: Tutorials:

   notebooks/hfs_model
   notebooks/hfs_model_anomalies
   notebooks/hfs_ratio_model
   notebooks/optimization

.. toctree::
   :maxdepth: 2
   :caption: API:

   modules
