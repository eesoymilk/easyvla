FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TOKENIZERS_PARALLELISM=false

# System dependencies — Ubuntu 22.04 ships Python 3.10
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

WORKDIR /octo

# --- deps layer (cached unless octo requirements.txt changes) ---
COPY models/octo/requirements.txt .

# Install JAX with CUDA 12 first so the later `jax==0.4.20` line in
# requirements.txt is already satisfied and won't pull a CPU-only jaxlib.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "jax[cuda12_pip]==0.4.20" \
        -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir mediapy opencv-python-headless

# --- octo model (frozen upstream) ---
COPY models/octo /octo/models/octo
RUN pip install --no-cache-dir -e /octo/models/octo

# --- custom scripts (finetune entrypoint + transforms) ---
COPY scripts/ /octo/scripts/
ENV PYTHONPATH="/octo/scripts:${PYTHONPATH}"

# /data and /experiments are mount points at runtime
VOLUME ["/data", "/experiments"]

CMD ["bash"]
