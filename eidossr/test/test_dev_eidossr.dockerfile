# This dockerfile simulates a user installation that
# manually edits the EidosSRCore backend and uses it from EidosSR.

ARG JLVERSION=1.11
ARG PYVERSION=3.12
ARG BASE_IMAGE=bullseye

FROM julia:${JLVERSION}-${BASE_IMAGE} AS jl
FROM python:${PYVERSION}-${BASE_IMAGE}

COPY --from=jl /usr/local/julia /usr/local/julia
ENV PATH="/usr/local/julia/bin:${PATH}"

WORKDIR /eidossr

# Copy package metadata first so the Docker cache survives unrelated source changes.
ADD ./pyproject.toml /eidossr/pyproject.toml
ADD ./LICENSE /eidossr/LICENSE
ADD ./README.md /eidossr/README.md

RUN mkdir /eidossr/eidossr
ADD ./eidossr/*.py /eidossr/eidossr/
ADD ./eidossr/juliapkg.json /eidossr/eidossr/juliapkg.json

RUN mkdir /eidossr/eidossr/_cli
ADD ./eidossr/_cli/*.py /eidossr/eidossr/_cli/

RUN mkdir /eidossr/eidossr/test

# Check out the exact revision selected by the frontend.
RUN git clone https://github.com/TAO-MINGYU/EidosSRCore.jl /srjl && \
    git -C /srjl checkout "$(python3 -c 'import json; print(json.load(open("eidossr/juliapkg.json"))["packages"]["EidosSRCore"]["rev"])')"

# Edit the retained SymbolicRegression module to create a new function:
RUN sed -i 's/module SymbolicRegression/module SymbolicRegression\n__test_function() = 2.3/' /srjl/src/SymbolicRegression.jl

# Edit EidosSR to use the custom version of EidosSRCore:
ADD ./eidossr/test/generate_dev_juliapkg.py /generate_dev_juliapkg.py
RUN python3 /generate_dev_juliapkg.py /eidossr/eidossr/juliapkg.json /srjl

# Install and pre-compile
RUN pip3 install --no-cache-dir . && python3 -c 'import eidossr'
