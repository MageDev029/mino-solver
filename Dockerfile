FROM ghcr.io/subnet112/solver-base:v1

# Stage 2 builds with --network=none. Base image already ships everything
# BaselineSwapSolver needs — extra pip installs would fail offline.

COPY . /app/solver/
WORKDIR /app/solver
