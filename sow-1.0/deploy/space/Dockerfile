# Self-host image for the SOW Ternary Mini chat app.
#
# NOTE: this Dockerfile is for running the app on your OWN machine (CPU or a
# dedicated GPU). Hugging Face **ZeroGPU** only works with the Gradio SDK, not
# with Docker Spaces — the live ZeroGPU Space is deployed from this same folder
# via README.md (sdk: gradio). See README for details.
#
# CPU (default, works anywhere):
#   docker build -t sow-ternary-chat .
#   docker run --rm -p 7860:7860 sow-ternary-chat
#
# GPU: swap the base image for a CUDA build of PyTorch, e.g.
#   FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime
# then `docker run --rm -p 7860:7860 --gpus all sow-ternary-chat`.

FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PORT=7860 \
    HF_HOME=/home/appuser/.cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0

# Non-root user with a writable home for the model cache.
RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY requirements.txt .
# Gradio is provided by the HF Gradio SDK on the Space; for the container we
# install it explicitly (pin matches the Space's sdk_version).
RUN pip install --no-cache-dir -r requirements.txt "gradio==5.50.0"

COPY --chown=appuser:appuser . /app

USER appuser
EXPOSE 7860
CMD ["python", "app.py"]
