"""The workbench must write uploads where resplit actually reads them.

Regression cover: train_app.py once hardcoded its own upload directory while
config pointed the `user_uploads` source somewhere else entirely. Uploads went
to disk, the app reported success, and training silently never saw them - no
error anywhere. Deriving the path from config makes divergence impossible, and
this test makes sure it stays derived.
"""

from __future__ import annotations

import ast
from pathlib import Path

from model_training import config

_APP = Path(__file__).resolve().parent.parent / "train_app.py"


def test_user_uploads_source_exists() -> None:
    names = [s["name"] for s in config.SOURCES]
    assert "user_uploads" in names, "train_app.py writes to the user_uploads source"


def test_app_does_not_hardcode_an_upload_path() -> None:
    """UPLOAD_ROOT must come from config, not a literal path."""
    tree = ast.parse(_APP.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "UPLOAD_ROOT" for t in node.targets
        ):
            source = ast.unparse(node.value)
            assert "config.SOURCES" in source, (
                f"UPLOAD_ROOT is not derived from config.SOURCES: {source}"
            )
            return
    raise AssertionError("UPLOAD_ROOT assignment not found in train_app.py")


def test_upload_root_is_inside_the_shared_data_root() -> None:
    """Uploads are data, so they belong with the data, not inside the code repo."""
    upload_root = next(s["root"] for s in config.SOURCES if s["name"] == "user_uploads")
    assert config.DATA_ROOT_EXTERNAL in upload_root.parents, (
        f"user_uploads should live under {config.DATA_ROOT_EXTERNAL}, got {upload_root}"
    )
