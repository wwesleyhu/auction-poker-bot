"""Load the official 2024 engine / skeleton from external/ (not vendored: no license file).
Tests that use these skip cleanly when external/ or eval7 is missing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ENGINE_DIR = Path(__file__).resolve().parents[1] / "external" / "engine-2024"


def load_engine():
    pytest.importorskip("eval7", reason="official engine needs eval7: uv sync --extra reference")
    if not (ENGINE_DIR / "engine.py").exists():
        pytest.skip("external/engine-2024 missing: run scripts/fetch_references.sh")
    sys.path.insert(0, str(ENGINE_DIR))  # engine.py does `from config import *`
    try:
        spec = importlib.util.spec_from_file_location("mit2024_engine", ENGINE_DIR / "engine.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ENGINE_DIR))
        sys.modules.pop("config", None)
    return mod


def load_skeleton():
    skel = ENGINE_DIR / "python_skeleton"
    if not skel.exists():
        pytest.skip("external/engine-2024 missing: run scripts/fetch_references.sh")
    sys.path.insert(0, str(skel))
    try:
        import skeleton.actions as actions
        import skeleton.states as states
    finally:
        sys.path.remove(str(skel))
    return actions, states
