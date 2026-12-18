"""Frames Engine: tools/frames/sync.py, on throwaway git repositories standing in for upstream ComfyUI and for Frames Engine."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SYNC = Path(__file__).resolve().parents[2] / "tools" / "frames" / "sync.py"
ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_NOSYSTEM": "1"}


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, env=ENV, check=True, capture_output=True, text=True).stdout.strip()


def write(repo, name, text):
    (repo / name).write_text(text, encoding="utf-8", newline="\n")


def commit(repo, message, tag=None, **files):
    for name, text in files.items():
        write(repo, name, text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    if tag:
        git(repo, "tag", tag)


REQS_1 = "comfyui-frontend-package==1.0\ncomfyui-workflow-templates==1.0\ncomfyui-embedded-docs==1.0\ntorch\n"
REQS_2 = "comfyui-frontend-package==2.0\ncomfyui-workflow-templates==2.0\ncomfyui-embedded-docs==2.0\ntorch\nnumpy\n"


@pytest.fixture
def repos(tmp_path):
    """upstream: v0.0.9 -> v0.1.0 -> v0.2.0 (only requirements change) -> v0.3.0 (server.py changes where we changed it).
    ours: upstream branch at v0.1.0, main = v0.1.0 + the Frames Engine changes."""
    up = tmp_path / "upstream"
    up.mkdir()
    git(up, "init", "-q", "-b", "master")
    commit(up, "old", "v0.0.9", **{"requirements.txt": REQS_1, "server.py": "version = 'old'\n"})
    commit(up, "first", "v0.1.0", **{"server.py": "version = '0.1.0'\nname = 'ComfyUI'\n"})
    commit(up, "second", "v0.2.0", **{"requirements.txt": REQS_2})
    commit(up, "third", "v0.3.0", **{"server.py": "version = '0.3.0'\nname = 'ComfyUI 2'\n"})
    ours = tmp_path / "ours"
    git(tmp_path, "clone", "-q", str(up), str(ours))
    git(ours, "remote", "rename", "origin", "comfy")
    git(ours, "checkout", "-q", "-b", "upstream", "v0.1.0")
    git(ours, "checkout", "-q", "-b", "main", "v0.1.0")
    commit(ours, "frames", **{"requirements.txt": "comfyui-workflow-templates==1.0\ntorch\n", "server.py": "version = '0.1.0'\nname = 'Frames Engine'\n"})
    return up, ours


def sync(repo, *args):
    return subprocess.run([sys.executable, str(SYNC), *args], cwd=repo, env=ENV, capture_output=True, text=True)


def test_requirements_conflict_is_solved_and_our_changes_stay(repos):
    _, ours = repos
    result = sync(ours, "v0.2.0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert git(ours, "rev-parse", "upstream") == git(ours, "rev-parse", "v0.2.0^{commit}")
    reqs = (ours / "requirements.txt").read_text(encoding="utf-8")
    assert "comfyui-frontend-package" not in reqs and "comfyui-embedded-docs" not in reqs
    assert "comfyui-workflow-templates==2.0" in reqs and "numpy" in reqs, "upstream's new versions come in"
    assert "Frames Engine" in (ours / "server.py").read_text(encoding="utf-8"), "our other change stays"
    assert git(ours, "status", "--porcelain") == ""
    assert git(ours, "log", "-1", "--format=%s") == "Bring in ComfyUI v0.2.0"


def test_another_conflict_stops_and_lists_the_file(repos):
    _, ours = repos
    sync(ours, "v0.2.0")
    result = sync(ours, "v0.3.0")
    assert result.returncode == 1
    assert "server.py" in result.stdout
    assert "requirements.txt" not in result.stdout.split("Merge conflicts")[-1], "requirements.txt is not listed when it was solved"


def test_an_older_release_is_refused(repos):
    _, ours = repos
    before = git(ours, "rev-parse", "upstream")
    result = sync(ours, "v0.0.9")
    assert result.returncode != 0
    assert "does not come after" in result.stdout + result.stderr
    assert git(ours, "rev-parse", "upstream") == before, "upstream is not moved backwards"


def test_uncommitted_changes_are_refused(repos):
    _, ours = repos
    write(ours, "server.py", "dirty\n")
    result = sync(ours, "v0.2.0")
    assert result.returncode != 0
    assert "uncommitted" in result.stdout + result.stderr


def test_a_missing_tag_fails_without_touching_anything(repos):
    _, ours = repos
    before = (git(ours, "rev-parse", "upstream"), git(ours, "rev-parse", "main"))
    result = sync(ours, "v9.9.9")
    assert result.returncode != 0
    assert (git(ours, "rev-parse", "upstream"), git(ours, "rev-parse", "main")) == before


@pytest.mark.parametrize("args", [[], ["0.2.0"], ["v0.2.0", "extra"]])
def test_wrong_arguments_show_the_usage(repos, args):
    _, ours = repos
    result = sync(ours, *args)
    assert result.returncode != 0
    assert "sync.py" in result.stdout + result.stderr
