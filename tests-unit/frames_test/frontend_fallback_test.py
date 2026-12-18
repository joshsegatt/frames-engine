"""Frames Engine: the page served when the ComfyUI web interface is not installed, and the version (see PATCHES.md)."""

import re
from pathlib import Path
from unittest.mock import patch

import pytest

import frames_engine_version
from app.frontend_management import FrontendManager

ROOT = Path(__file__).resolve().parents[2]


def test_without_the_interface_package_the_frames_page_is_served():
    with patch.object(FrontendManager, "_package_frontend_path", return_value=None):
        path = Path(FrontendManager.default_frontend_path())
    assert path == ROOT / "frames_web"
    assert "Frames Engine is running" in (path / "index.html").read_text(encoding="utf-8")


def test_with_the_interface_package_installed_it_is_still_served():
    with patch.object(FrontendManager, "_package_frontend_path", return_value="/the/comfyui/interface"):
        assert FrontendManager.default_frontend_path() == "/the/comfyui/interface"


def test_without_the_package_and_without_the_page_it_stops_like_upstream(tmp_path):
    # The fallback only applies when frames_web/ ships with the engine; otherwise the upstream error stays.
    missing = tmp_path / "app" / "frontend_management.py"
    with patch.object(FrontendManager, "_package_frontend_path", return_value=None), patch("app.frontend_management.__file__", str(missing)):
        with pytest.raises(SystemExit):
            FrontendManager.default_frontend_path()


def test_the_left_out_packages_are_not_required():
    names = [re.split(r"[<>=~!\[ ;]", line.strip(), maxsplit=1)[0].lower() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    assert "comfyui-frontend-package" not in names
    assert "comfyui-embedded-docs" not in names
    # The templates stay: FramesUI reads the ready-made workflows from them.
    assert "comfyui-workflow-templates" in names


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", frames_engine_version.__version__)
