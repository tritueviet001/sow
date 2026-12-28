FROM python:3.12-slim

WORKDIR /app

# CPU-only torch wheel keeps the image small; the Space runs on cpu-basic (2 vCPU).
# Pinned to the version the repo trains and evaluates with, so the Space and a local
# checkout run the same kernels.
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# The checkpoint is downloaded at startup, not baked into the image, so a restart picks up
# whatever the relay repo holds now. Both of these need to point somewhere writable: the
# container's HOME is not guaranteed to be.
ENV HF_HOME=/tmp/hf
# Xet is what huggingface_hub 1.x actually transfers over; the old HF_HUB_ENABLE_HF_TRANSFER
# is deprecated and only earns a warning in the Space log now.
ENV HF_XET_HIGH_PERFORMANCE=1

# One model decoding on 2 vCPU: let torch use both (see SOW_THREADS in app.py).
ENV OMP_NUM_THREADS=2
ENV MKL_NUM_THREADS=2

# HF Spaces expects the app to listen on this port (see README.md app_port).
ENV PORT=7860
EXPOSE 7860

CMD ["python3", "app.py"]
