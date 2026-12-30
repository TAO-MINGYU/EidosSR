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

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY eidossr/ ./eidossr/

# Check out the exact revision selected by the frontend.
RUN git clone https://github.com/TAO-MINGYU/EidosSRCore.jl /srjl && \
    git -C /srjl checkout "$(python3 -c 'import json; print(json.load(open("eidossr/juliapkg.json"))["packages"]["EidosSRCore"]["rev"])')"

# The release pin may predate the engine rename.
RUN engine=SearchEngine && \
    if [ ! -f /srjl/src/$engine.jl ]; then engine=SymbolicRegression; fi && \
    sed -i "/^module $engine$/a __test_function() = 2.3" "/srjl/src/$engine.jl"

# Edit EidosSR to use the custom version of EidosSRCore:
RUN python3 eidossr/test/generate_dev_juliapkg.py eidossr/juliapkg.json /srjl

# Import the installed package outside the source directory.
WORKDIR /tmp
RUN pip3 install --no-cache-dir /eidossr && python3 -c 'import eidossr'
