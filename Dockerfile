# Reproduce the headline numbers without installing anything on the host.
#
#   docker build -t lang2act .
#   docker run --rm lang2act                      # test suite
#   docker run --rm lang2act make reproduce       # every model-free table
#
# CPU-only and headless: EGL provides the GL context the renderer needs, so the
# vision backend works here with no display.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MUJOCO_GL=egl

RUN apt-get update && apt-get install -y --no-install-recommends \
        git make libegl1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The Panda model only -- a full Menagerie clone is gigabytes for 44 MB of use.
RUN git clone --filter=blob:none --sparse --depth 1 \
        https://github.com/google-deepmind/mujoco_menagerie.git \
        third_party/mujoco_menagerie \
    && git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[dev]"

COPY eval ./eval
COPY tests ./tests
COPY scripts ./scripts
COPY Makefile ./

# `make install` would build a second venv; inside the image pip is already the
# environment, so the Makefile's PY is pointed at the interpreter on PATH.
ENV PY=python

CMD ["python", "-m", "pytest", "-q"]
