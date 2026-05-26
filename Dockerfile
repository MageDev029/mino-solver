FROM ghcr.io/subnet112/solver-base:v1

# Stage 2 builds with --network=none. Base image already ships everything
# BaselineSwapSolver needs — extra pip installs would fail offline.

COPY . /app/solver/
WORKDIR /app/solver

# Emergency kill-switch: set MINOTAUR_DISABLE_ENRICHED=1 to fall back to the
# baseline plan unchanged. Leave commented out for normal operation.
# ENV MINOTAUR_DISABLE_ENRICHED=1
