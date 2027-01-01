FROM python:3.12-slim

# ffmpeg reads camera sound; libgl1 and libglib2.0-0 are for OpenCV; libportaudio2
# is for a microphone.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 libportaudio2 tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first. Otherwise ultralytics pulls several GB of CUDA libraries.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Dependencies on their own layer, so editing code does not reinstall them.
COPY pyproject.toml README.md ./
RUN mkdir nannycam && touch nannycam/__init__.py \
    && pip install --no-cache-dir ".[workbench]" \
    && pip uninstall -y nannycam && rm -r nannycam

COPY models ./models
COPY nannycam ./nannycam
COPY inspector.py ./
COPY .streamlit ./.streamlit
RUN pip install --no-cache-dir --no-deps --editable . \
    && nannycam fetch-models \
    # Fail the build, not the night, if the models are Git LFS placeholders.
    && python -c "from nannycam.cli import make_detector; from nannycam.config import PipelineConfig; make_detector(PipelineConfig(_env_file=None))"

RUN useradd --create-home --uid 1000 nannycam && mkdir data && chown nannycam data
USER nannycam
ENV YOLO_CONFIG_DIR=/tmp PYTHONUNBUFFERED=1
VOLUME /app/data
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8080/healthz', timeout=3)"

ENTRYPOINT ["nannycam"]
CMD ["run"]
