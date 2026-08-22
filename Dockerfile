FROM python:3.11-slim

# Runtime libs opencv-python and torch/ultralytics link against.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# CPU-only torch first — otherwise ultralytics pulls the full NVIDIA CUDA wheel
# stack (multi-GB) even though this image never touches a GPU.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Pre-baked YOLO weights so the container never needs network access at runtime.
COPY yolov8n.pt yolov8n-pose.pt ./
# Stage-2.1 fine-tuned baby/adult checkpoint (optional — falls back to the
# pretrained weights above + a size heuristic if this path is empty).
COPY models ./models

COPY nannycam ./nannycam
COPY scripts ./scripts
COPY inspector.py .
COPY pyproject.toml .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "inspector.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
