"""Unit tests for install.py root installer and systemd unit rendering."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

import install as installer
from sysbackup.domain import CommandResult

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeInstallRunner:
    def __init__(
        self,
        *,
        calendar_rc: int = 0,
        calendar_stdout: bytes = b"Normalized form: *-*-* 05:17:00\nNext elapse: Sun 2026-12-20\n",
        compile_rc: int = 0,
        systemctl_fail_on: str | None = None,
    ) -> None:
        self.calendar_rc = calendar_rc
        self.calendar_stdout = calendar_stdout
        self.compile_rc = compile_rc
        self.systemctl_fail_on = systemctl_fail_on
        self.calls: list[list[str]] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = list(argv)
        self.calls.append(cmd)
        if cmd[:2] == ["systemd-analyze", "calendar"]:
            return CommandResult(
                self.calendar_rc,
                self.calendar_stdout,
                b"invalid calendar\n" if self.calendar_rc else b"",
            )
        if len(cmd) >= 4 and cmd[1:3] == ["-m", "compileall"]:
            if self.compile_rc == 0:
                stage_dir = Path(cmd[-1])
                cache_dir = stage_dir / "__pycache__"
                cache_dir.mkdir(exist_ok=True)
                (cache_dir / "__init__.cpython-313.pyc").write_bytes(b"compiled")
            return CommandResult(
                self.compile_rc,
                b"",
                b"compileall error\n" if self.compile_rc else b"",
            )
        if cmd[0] == "systemctl":
            if self.systemctl_fail_on is not None and self.systemctl_fail_on in cmd:
                return CommandResult(1, b"", b"systemctl failed\n")
            return CommandResult(0, b"", b"")
        raise AssertionError(f"Unexpected command: {cmd}")


def _make_fake_repo(tmp_path: Path, dest_root: Path) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(
        REPO_ROOT / "sysbackup",
        repo / "sysbackup",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (repo / "systemd").mkdir()
    shutil.copyfile(
        REPO_ROOT / "systemd" / "sysbackup.service",
        repo / "systemd" / "sysbackup.service",
    )
    shutil.copyfile(REPO_ROOT / "systemd" / "sysbackup.timer", repo / "systemd" / "sysbackup.timer")
    cfg_text = (REPO_ROOT / "config.toml").read_text(encoding="utf-8").replace(
        'dest_root = "/ext/Backup/debian-root"',
        f'dest_root = "{dest_root}"',
    )
    (repo / "config.toml").write_text(cfg_text, encoding="utf-8")
    return repo


class TestSystemdEscapingAndCalendar:
    def test_escape_systemd_path(self) -> None:
        assert installer.escape_systemd_path(Path("/ext/Backup/debian-root")) == (
            "/ext/Backup/debian-root"
        )
        assert installer.escape_systemd_path(Path("/ext/100%/backup")) == "/ext/100%%/backup"
        assert installer.escape_systemd_path(Path("/ext/My Backup/root")) == (
            '"/ext/My Backup/root"'
        )
        assert installer.escape_systemd_path(Path("/ext/It's/backup")) == (
            '"/ext/It\'s/backup"'
        )
        assert installer.escape_systemd_path(Path('/ext/100%/a"b\\c')) == (
            '"/ext/100%%/a\\"b\\\\c"'
        )

        for bad in ("/bad\x00path", "/bad\npath", "/bad\rpath"):
            with pytest.raises(installer.InstallError, match="NUL or newline"):
                installer.escape_systemd_path(Path(bad))

    def test_render_service_unit_quotes_spaces_in_all_paths(self) -> None:
        tmpl = (REPO_ROOT / "systemd" / "sysbackup.service").read_text(encoding="utf-8")
        rendered = installer.render_service_unit(
            tmpl,
            lib_dir=Path("/opt/my lib/100%"),
            config_path=Path("/etc/sys backup/config.toml"),
            dest_root=Path("/ext/My 'Backup'/root"),
        )
        assert 'Environment="PYTHONPATH=/opt/my lib/100%%"' in rendered
        assert (
            'ExecStart=/usr/bin/python3 -sP -m sysbackup '
            '--config "/etc/sys backup/config.toml"'
        ) in rendered
        assert 'ReadWritePaths="/ext/My \'Backup\'/root"' in rendered

    def test_validate_on_calendar_rejects_empty_never_and_invalid(self) -> None:
        ok_runner = _FakeInstallRunner()
        assert installer.validate_on_calendar("*-*-* 05:17:00", ok_runner) == "*-*-* 05:17:00"
        assert ok_runner.calls[0] == ["systemd-analyze", "calendar", "--", "*-*-* 05:17:00"]

        for bad_expr in ("", "   ", " *-*-* 05:17:00", "foo\nbar", "foo\x00bar"):
            with pytest.raises(installer.InstallError):
                installer.validate_on_calendar(bad_expr, ok_runner)

        fail_runner = _FakeInstallRunner(calendar_rc=1)
        with pytest.raises(installer.InstallError, match="rejected OnCalendar"):
            installer.validate_on_calendar("--bad-flag", fail_runner)
        assert fail_runner.calls[0] == ["systemd-analyze", "calendar", "--", "--bad-flag"]

        never_runner = _FakeInstallRunner(
            calendar_rc=0,
            calendar_stdout=b"Normalized form: 2020-01-01 00:00:00\nNext elapse: never\n",
        )
        with pytest.raises(installer.InstallError, match="never elapses"):
            installer.validate_on_calendar("2020-01-01 00:00:00", never_runner)


class TestRunInstall:
    def test_non_root_fails_fast(self, tmp_path: Path) -> None:
        repo = _make_fake_repo(tmp_path, tmp_path / "dest")
        with pytest.raises(installer.InstallError, match="run as root"):
            installer.run_install(
                repo_root=repo,
                lib_dir=tmp_path / "lib",
                etc_dir=tmp_path / "etc",
                systemd_dir=tmp_path / "systemd",
                euid=lambda: 1000,
                runner=_FakeInstallRunner(),
                chown_root=False,
            )

    def test_install_stages_py_only_compiles_bytecode_and_syncs_units(
        self, tmp_path: Path
    ) -> None:
        dest = tmp_path / "My 100% Backup"
        repo = _make_fake_repo(tmp_path, dest)

        # Plant poisoned __pycache__ and symlink inside repo/sysbackup; must NOT be copied!
        poison_dir = repo / "sysbackup" / "__pycache__"
        poison_dir.mkdir()
        (poison_dir / "poison.cpython-313.pyc").write_bytes(b"EVIL_PYC")
        (repo / "sysbackup" / "rogue_link.py").symlink_to("/etc/passwd")

        lib_dir = tmp_path / "lib"
        etc_dir = tmp_path / "etc"
        systemd_dir = tmp_path / "systemd_out"
        runner = _FakeInstallRunner()

        installer.run_install(
            repo_root=repo,
            lib_dir=lib_dir,
            etc_dir=etc_dir,
            systemd_dir=systemd_dir,
            on_calendar="*-*-* 04:30:00",
            euid=lambda: 0,
            runner=runner,
            chown_root=False,
        )

        installed_pkg = lib_dir / "sysbackup"
        assert (installed_pkg / "__init__.py").is_file()
        assert not (installed_pkg / "rogue_link.py").exists()
        assert not (installed_pkg / "__pycache__" / "poison.cpython-313.pyc").exists()
        assert (installed_pkg / "__pycache__" / "__init__.cpython-313.pyc").is_file()
        assert dest.is_dir()
        assert (etc_dir / "config.toml").is_file()
        assert (etc_dir / "config.toml.example").is_file()

        service_text = (systemd_dir / "sysbackup.service").read_text(encoding="utf-8")
        assert f"Environment=PYTHONPATH={lib_dir}" in service_text
        expected_exec = (
            f"ExecStart=/usr/bin/python3 -sP -m sysbackup --config {etc_dir / 'config.toml'}"
        )
        assert expected_exec in service_text
        assert f'ReadWritePaths="{str(dest).replace("%", "%%")}"' in service_text

        timer_text = (systemd_dir / "sysbackup.timer").read_text(encoding="utf-8")
        assert "OnCalendar=*-*-* 04:30:00\n" in timer_text

        assert ["systemctl", "daemon-reload"] in runner.calls
        assert ["systemctl", "enable", "--now", "sysbackup.timer"] in runner.calls
        compile_calls = [c for c in runner.calls if len(c) >= 4 and c[1:3] == ["-m", "compileall"]]
        assert len(compile_calls) == 1
        assert compile_calls[0][:5] == ["/usr/bin/python3", "-m", "compileall", "-q", "-d"]
        assert compile_calls[0][5] == str(installed_pkg)

        # Upgrade scenario:
        # 1. Remove an old module file from repo and add stale file in installed_pkg
        (installed_pkg / "stale_removed.py").write_text("# stale", encoding="utf-8")
        # 2. Customize active config.toml with new dest_root; example must update, active preserved!
        custom_dest = tmp_path / "Custom Dest"
        custom_cfg = (etc_dir / "config.toml").read_text(encoding="utf-8").replace(
            str(dest), str(custom_dest)
        )
        (etc_dir / "config.toml").write_text(custom_cfg, encoding="utf-8")

        runner2 = _FakeInstallRunner()
        installer.run_install(
            repo_root=repo,
            lib_dir=lib_dir,
            etc_dir=etc_dir,
            systemd_dir=systemd_dir,
            on_calendar="*-*-* 05:17:00",
            euid=lambda: 0,
            runner=runner2,
            chown_root=False,
        )

        assert not (installed_pkg / "stale_removed.py").exists()
        assert not (lib_dir / "sysbackup.old").exists()
        assert str(custom_dest) in (etc_dir / "config.toml").read_text(encoding="utf-8")
        assert str(dest) in (etc_dir / "config.toml.example").read_text(encoding="utf-8")
        assert custom_dest.is_dir()
        service_text2 = (systemd_dir / "sysbackup.service").read_text(encoding="utf-8")
        assert f'ReadWritePaths="{custom_dest}"' in service_text2

    def test_symlink_dest_root_and_systemctl_failure_fail_closed(self, tmp_path: Path) -> None:
        real_dest = tmp_path / "real_dest"
        real_dest.mkdir()
        link_dest = tmp_path / "link_dest"
        link_dest.symlink_to(real_dest)
        repo = _make_fake_repo(tmp_path, link_dest)

        with pytest.raises(installer.InstallError, match="symlink"):
            installer.run_install(
                repo_root=repo,
                lib_dir=tmp_path / "lib",
                etc_dir=tmp_path / "etc",
                systemd_dir=tmp_path / "systemd_out",
                euid=lambda: 0,
                runner=_FakeInstallRunner(),
                chown_root=False,
            )

        valid_dest = tmp_path / "valid_dest"
        repo_ok = _make_fake_repo(tmp_path / "r2", valid_dest)
        with pytest.raises(installer.InstallError, match=r"systemctl.*failed"):
            installer.run_install(
                repo_root=repo_ok,
                lib_dir=tmp_path / "lib2",
                etc_dir=tmp_path / "etc2",
                systemd_dir=tmp_path / "systemd_out2",
                euid=lambda: 0,
                runner=_FakeInstallRunner(systemctl_fail_on="enable"),
                chown_root=False,
            )

    def test_compileall_failure_cleans_stage_and_preserves_existing_install(
        self, tmp_path: Path
    ) -> None:
        dest = tmp_path / "dest"
        repo = _make_fake_repo(tmp_path, dest)
        lib_dir = tmp_path / "lib"
        etc_dir = tmp_path / "etc"
        systemd_dir = tmp_path / "systemd_out"

        installer.run_install(
            repo_root=repo,
            lib_dir=lib_dir,
            etc_dir=etc_dir,
            systemd_dir=systemd_dir,
            euid=lambda: 0,
            runner=_FakeInstallRunner(),
            chown_root=False,
        )
        sentinel = lib_dir / "sysbackup" / "sentinel.py"
        sentinel.write_text("# existing install\n", encoding="utf-8")

        with pytest.raises(installer.InstallError, match="Bytecode compilation failed"):
            installer.run_install(
                repo_root=repo,
                lib_dir=lib_dir,
                etc_dir=etc_dir,
                systemd_dir=systemd_dir,
                euid=lambda: 0,
                runner=_FakeInstallRunner(compile_rc=1),
                chown_root=False,
            )

        assert [p.name for p in lib_dir.iterdir()] == ["sysbackup"]
        assert sentinel.read_text(encoding="utf-8") == "# existing install\n"

    def test_swap_rename_failure_rolls_back_old_package(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dest = tmp_path / "dest"
        repo = _make_fake_repo(tmp_path, dest)
        lib_dir = tmp_path / "lib"
        etc_dir = tmp_path / "etc"
        systemd_dir = tmp_path / "systemd_out"

        installer.run_install(
            repo_root=repo,
            lib_dir=lib_dir,
            etc_dir=etc_dir,
            systemd_dir=systemd_dir,
            euid=lambda: 0,
            runner=_FakeInstallRunner(),
            chown_root=False,
        )
        marker = lib_dir / "sysbackup" / "marker.py"
        marker.write_text("# keep me\n", encoding="utf-8")

        real_rename = os.rename

        def fail_stage_swap(src: Path, dst: Path) -> None:
            if (
                Path(src).name.startswith(".sysbackup-stage-")
                and Path(dst) == lib_dir / "sysbackup"
            ):
                raise OSError("simulated swap failure")
            real_rename(src, dst)

        monkeypatch.setattr(os, "rename", fail_stage_swap)
        with pytest.raises(installer.InstallError, match="Failed to swap staged package"):
            installer.run_install(
                repo_root=repo,
                lib_dir=lib_dir,
                etc_dir=etc_dir,
                systemd_dir=systemd_dir,
                euid=lambda: 0,
                runner=_FakeInstallRunner(),
                chown_root=False,
            )
        assert marker.read_text(encoding="utf-8") == "# keep me\n"
        assert [p.name for p in lib_dir.iterdir()] == ["sysbackup"]

    def test_running_install_py_writes_no_repo_pycache(self, tmp_path: Path) -> None:
        dest = tmp_path / "dest"
        repo = _make_fake_repo(tmp_path, dest)
        shutil.copyfile(REPO_ROOT / "install.py", repo / "install.py")
        out_root = tmp_path / "out"
        script = (
            "import runpy\n"
            "from dataclasses import dataclass\n"
            "from pathlib import Path\n"
            "@dataclass\n"
            "class R:\n"
            "    returncode: int\n"
            "    stdout: bytes\n"
            "    stderr: bytes\n"
            "class Runner:\n"
            "    def run(self, argv, *, env=None):\n"
            "        return R(0, b'Next elapse: Sun 2026-12-20\\n', b'')\n"
            f"ns = runpy.run_path({str(repo / 'install.py')!r})\n"
            f"ns['run_install'](repo_root=Path({str(repo)!r}), "
            f"lib_dir=Path({str(out_root / 'lib')!r}), "
            f"etc_dir=Path({str(out_root / 'etc')!r}), "
            f"systemd_dir=Path({str(out_root / 'systemd')!r}), "
            "euid=lambda: 0, runner=Runner(), chown_root=False)\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert not (repo / "sysbackup" / "__pycache__").exists()
        assert not (repo / "__pycache__").exists()
        assert os.access(REPO_ROOT / "install.py", os.X_OK)
