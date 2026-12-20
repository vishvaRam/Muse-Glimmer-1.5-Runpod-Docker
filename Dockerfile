# ============================================================
# MUSE INFERENCE SERVER (ExecuTorch CUDA)
# RunPod vLLM-style Template Image (No .env required)
# ============================================================

FROM vishva123/nvidia-cuda-13.2-cudnn-devel-ubuntu24.04-python-3.12

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# ============================================================
# ENVIRONMENT
# ============================================================

WORKDIR /workspace

ENV PATH="/opt/venv/bin:/usr/local/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
ENV HF_HOME="/workspace/.cache/huggingface"
ENV HF_XET_HIGH_PERFORMANCE=1

# ============================================================
# INSTALL MUSE INFERENCE & UV
# ============================================================

RUN python -m pip install --upgrade pip setuptools wheel uv && \
    uv pip install --system \
    muse-inference \
    huggingface_hub \
    hf_xet \
    hf_transfer \
    openai \
    Pillow

# ============================================================
# WORKSPACE & VERIFY
# ============================================================

RUN mkdir -p /workspace /workspace/.cache/huggingface && \
    python --version && \
    uv --version && \
    muse-inference --help >/dev/null

# ============================================================
# EXPOSE PORTS
# ============================================================

EXPOSE 8000

# ============================================================
# ENTRYPOINT (vLLM-style CLI passthrough)
# ============================================================

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/bin/bash", "/usr/local/bin/entrypoint.sh"]