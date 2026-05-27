FROM ghcr.io/subnet112/solver-base:v1

# The base image does NOT actually ship web3 (despite what its README says),
# so RPC-based pool discovery is dead unless we install it ourselves. Stage 2
# screening builds with --network=none, so we can't `pip install` from PyPI;
# bundle prebuilt wheels in the repo and install from local files instead.
COPY wheels /app/solver/wheels
RUN pip install --no-cache-dir --no-index --find-links /app/solver/wheels \
        "web3>=6.15.0" \
    && rm -rf /app/solver/wheels

COPY . /app/solver/
WORKDIR /app/solver

# Emergency kill-switch: set MINOTAUR_DISABLE_ENRICHED=1 to fall back to the
# baseline plan unchanged. Leave commented out for normal operation.
# ENV MINOTAUR_DISABLE_ENRICHED=1
