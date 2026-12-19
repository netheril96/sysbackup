"""Static bundle verification tests for config, encoding, line endings, and systemd units."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from sysbackup.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent

_TEXT_SUFFIXES = frozenset({".py", ".toml", ".md", ".service", ".timer"})
_IGNORED_DIRS = frozenset({".git", ".pytest_cache", ".ruff_cache", "__pycache__"})


def _iter_repo_text_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if any(part in _IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file() and (
            path.suffix in _TEXT_SUFFIXES or path.name in {".gitignore", "Containerfile"}
        ):
            files.append(path)
    return files


class TestStaticBundle:
    def test_default_config_toml_loads_cleanly(self) -> None:
        cfg = load_config(REPO_ROOT / "config.toml")
        assert cfg.source_root == Path("/")
        assert cfg.dest_root == Path("/ext/Backup/debian-root")

    def test_all_repo_text_files_are_utf8_without_bom_and_lf_only(self) -> None:
        files = _iter_repo_text_files()
        assert len(files) > 0
        for file_path in files:
            raw = file_path.read_bytes()
            assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {file_path}"
            raw.decode("utf-8")
            assert b"\r" not in raw, f"CRLF/CR line ending found in {file_path}"

    def test_systemd_units_and_default_calendar_pass_systemd_analyze(self) -> None:
        if shutil.which("systemd-analyze") is None:
            pytest.skip("systemd-analyze is not available")

        verify_res = subprocess.run(
            [
                "systemd-analyze",
                "verify",
                str(REPO_ROOT / "systemd" / "sysbackup.service"),
                str(REPO_ROOT / "systemd" / "sysbackup.timer"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert verify_res.returncode == 0, verify_res.stderr or verify_res.stdout

        cal_res = subprocess.run(
            ["systemd-analyze", "calendar", "--", "*-*-* 05:17:00"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert cal_res.returncode == 0, cal_res.stderr or cal_res.stdout
        assert "Next elapse: never" not in cal_res.stdout
