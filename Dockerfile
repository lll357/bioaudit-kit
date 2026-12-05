# Reproducible Python + R Dual-Stack Container for bioaudit-kit
# Build:  docker build -t bioaudit-kit:0.7.0 .
# Check:  docker run --rm bioaudit-kit:0.7.0 env-check
# Demo:   docker run --rm -v "$PWD/demo_out:/work/out" bioaudit-kit:0.7.0 demo --out /work/out --run-r
# Web UI: docker run --rm -p 8765:8765 -v "$PWD/ui:/work/ui" bioaudit-kit:0.7.0 ui --host 0.0.0.0 --port 8765 --workspace /work/ui

FROM rocker/r-ver:4.4.1

LABEL org.opencontainers.image.title="bioaudit-kit" \
      org.opencontainers.image.description="Reviewer-grade reproducible Python + R multi-omics audit engine" \
      org.opencontainers.image.source="https://github.com/lll357/bioaudit-kit" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BIOAUDIT_RSCRIPT=/usr/local/bin/Rscript

# 1. System libraries for Python 3.11, scientific wheels, matplotlib/pillow, and Bioconductor builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    git \
    curl \
    ca-certificates \
    libcurl4-openssl-dev \
    libssl-dev \
    libxml2-dev \
    libfontconfig1-dev \
    libfreetype6-dev \
    libpng-dev \
    libjpeg-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# 2. Core R dual-stack packages (CRAN + Bioconductor limma & GSVA)
RUN Rscript -e "options(repos = c(CRAN = 'https://cloud.r-project.org')); \
    install.packages(c('jsonlite', 'dplyr', 'tidyr', 'BiocManager'), Ncpus = 2); \
    BiocManager::install(c('limma', 'GSVA'), update = FALSE, ask = FALSE, Ncpus = 2)"

# 3. Install bioaudit-kit into a clean isolated Python venv
WORKDIR /opt/bioaudit-kit
COPY pyproject.toml README.md LICENSE CITATION.cff ./
COPY src ./src
COPY r ./r
COPY examples ./examples

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip setuptools wheel \
    && /opt/venv/bin/pip install ".[dev]"

ENV PATH="/opt/venv/bin:${PATH}"

EXPOSE 8765

# 4. Non-root execution user & default working directory
RUN useradd -m -u 1000 bioaudit && mkdir -p /work && chown -R bioaudit:bioaudit /work
USER bioaudit
WORKDIR /work

ENTRYPOINT ["bioaudit"]
CMD ["env-check"]
