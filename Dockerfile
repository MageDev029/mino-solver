FROM ghcr.io/subnet112/solver-base:v1

# Stage 2 builds with --network=none. Base image already ships everything
# BaselineSwapSolver needs — extra pip installs would fail offline.

COPY . /app/solver/
WORKDIR /app/solver

# Toggle the split path off to isolate whether the regression is in
# my split code or in the new imports/identity changes.
ENV MINOTAUR_DISABLE_SPLIT=1
