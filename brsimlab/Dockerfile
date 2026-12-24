# BR-SimLab v0.2.0 — Reproducible Linux Runtime with Landlock + libseccomp
#
# Build from the repository root:
#   docker build -t brsimlab:v0.2.0 -f brsimlab/Dockerfile .
#
# Run on Linux / macOS / Windows (mount your unpacked data folder to /data):
#   docker run --rm -it --security-opt seccomp=unconfined \
#     -v "$(pwd)/work:/data" \
#     brsimlab:v0.2.0 \
#     brsimlab validate-policy --mission NE-RENEWABLES /app/brsimlab/examples/starter_policy
#
# Note: `--security-opt seccomp=unconfined` allows the inner BR-SimLab policy worker
# to activate its own strict Landlock ABI 4 + libseccomp filter on Docker Desktop.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    BRSIMLAB_DATA_ROOT=/data/brsimlab_data \
    BRSIMLAB_ENERGY_DB=/data/brsimlab_data/energy_warehouse.sqlite \
    BRSIMLAB_AGRO_DB=/data/agroeconsim/data/warehouse.sqlite \
    BRSIMLAB_AGRO_GEO=/data/agroeconsim/data/config/canonical_geography.json

RUN apt-get update \
    && apt-get install -y --no-install-recommends libseccomp2 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy BR-SimLab package + ONS reference load profiles
COPY brsimlab /app/brsimlab
COPY algofinder/algofinder/data/instances/load_profiles_ons_2026.json \
     /app/algofinder/algofinder/data/instances/load_profiles_ons_2026.json

RUN pip install --no-cache-dir "/app/brsimlab[ml]"

WORKDIR /workspace
CMD ["brsimlab", "mission", "--mission", "NE-RENEWABLES"]
