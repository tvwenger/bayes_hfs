FROM continuumio/miniconda3:latest

# A C/C++ compiler, clang/libclang, and cmake are needed to build nutpie from source
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential clang libclang-dev cmake \
    && rm -rf /var/lib/apt/lists/*

COPY environment.yml /environment.yml
COPY requirements-dev.txt /requirements-dev.txt
RUN conda env create -f /environment.yml
ENV PATH="/opt/conda/envs/bayes_hfs-dev/bin:$PATH"
ENV CONDA_DEFAULT_ENV="bayes_hfs-dev"
RUN echo "conda activate bayes_hfs-dev" >> ~/.bashrc

# Build nutpie from source, then install bayes_hfs (and bayes_spec) from this repository
RUN pip install -r /requirements-dev.txt
COPY . /bayes_hfs
RUN pip install /bayes_hfs
