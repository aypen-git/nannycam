"""Stand in for the private test clip when it is not there.

Two suites read ``nannycam/test-fixtures/m2-res_640p.mp4``, which is footage of
real children and rightly not in the repository. They only need a decodable video of
that size and length, so noise with the same shape is generated for them. The real
clip is used when present.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def synthetic_clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("clip") / "synthetic.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (356, 640))
    base = np.random.default_rng(0).integers(0, 255, (80, 45, 3), np.uint8)
    base = cv2.resize(base, (356, 640))
    for i in range(748):
        writer.write(np.roll(base, i, axis=1))
    writer.release()
    return path


@pytest.fixture(autouse=True)
def _use_synthetic_clip(request, monkeypatch):
    clip = getattr(request.module, "FIXTURE", None)
    if clip is not None and not clip.exists():
        monkeypatch.setattr(request.module, "FIXTURE", request.getfixturevalue("synthetic_clip"))


@pytest.fixture(autouse=True)
def _no_personal_settings(monkeypatch, tmp_path_factory):
    """Tests must not read the developer's .env, let alone message their phone."""
    from nannycam.config import PipelineConfig

    monkeypatch.setitem(PipelineConfig.model_config, "env_file", None)
