# aggro-field-worker: Temporal activities + GEE, ML, PMTiles
FROM python:3.14-slim

WORKDIR /app

# System deps: libgeos for shapely, sops for GEE credential decryption, tippecanoe for PMTiles
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgeos-c1v5 curl git make g++ libsqlite3-dev zlib1g-dev \
    && curl -fsSL https://github.com/getsops/sops/releases/download/v3.9.4/sops-v3.9.4.linux.amd64 \
       -o /usr/local/bin/sops && chmod +x /usr/local/bin/sops \
    && git clone --depth 1 https://github.com/felt/tippecanoe.git /tmp/tippecanoe \
    && (cd /tmp/tippecanoe && make -j$(nproc) && make install) \
    && rm -rf /tmp/tippecanoe \
    && apt-get purge -y curl git make g++ libsqlite3-dev zlib1g-dev \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Install project
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e .

COPY . .
ENV PYTHONPATH=/app
ENV GEE_PROJECT=cpvv2-463207
ENV GEE_CREDENTIALS_ENC=secrets/gee/credentials.json.enc

# Run Temporal worker
CMD ["python", "run_worker.py"]
