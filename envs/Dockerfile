# Build from the repository root, not from envs/, since pip needs pyproject.toml
# and the rvlrs/ package directory:
#
#     docker build -f envs/Dockerfile -t rvlrs .
#
# This image is CPU-only.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /opt/rvlrs

COPY pyproject.toml README.md LICENSE ./
COPY rvlrs/ ./rvlrs/

RUN python -m pip install --upgrade pip && \
    python -m pip install '.[simulation]'

RUN useradd --create-home --shell /bin/bash rvlrs
USER rvlrs
WORKDIR /work

CMD ["python"]
