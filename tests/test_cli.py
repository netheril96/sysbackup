"""Unit and real -sP subprocess tests for sysbackup.cli."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sysbackup.cli import (
    configure_logging,
    format_dry_run_report,
    main,
    parse_now_timestamp,
)
from sysbackup.domain import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_LOCK_BUSY,
    EXIT_OK,
    LOCK_FILENAME,
    CommandResult,
    ConfigError,
    PrunePlan,
    SkipVerify,
    SnapshotId,
)
from sysbackup.snapshot import BackupLock, DryRunReport

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _restore_sysbackup_logger() -> Iterator[None]:
    pkg_logger = logging.getLogger("sysbackup")
    orig_handlers = list(pkg_logger.handlers)
    orig_level = pkg_logger.level
    orig_propagate = pkg_logger.propagate
    try:
        yield
    finally:
        for handler in list(pkg_logger.handlers):
            if handler not in orig_handlers:
                pkg_logger.removeHandler(handler)
                handler.close()
        pkg_logger.handlers[:] = orig_handlers
        pkg_logger.setLevel(orig_level)
        pkg_logger.propagate = orig_propagate


def _write_toml(path: Path, source_root: Path, dest_root: Path) -> Path:
    path.write_text(
        f"[paths]\n"
        f'source_root = "{source_root}"\n'
        f'dest_root = "{dest_root}"\n\n'
        f"[retention]\n"
        f"daily = 7\n"
        f"weekly = 4\n"
        f"monthly = 6\n"
        f'timezone = "Asia/Shanghai"\n\n'
        f"[verify]\n"
        f"weekday = 6\n\n"
        f"[rsync]\n"
        f'excludes = ["/var/cache/***", "/var/tmp/***"]\n',
        encoding="utf-8",
    )
    return path


def _run_cli_subprocess(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, "-sP", "-W", "error", "-m", "sysbackup", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class _FakeProbe:
    def __init__(self, verify_output: str = "") -> None:
        self.verify_output = verify_output
        self.verify_calls = 0

    def apt_manual(self) -> str:
        return "git\n"

    def apt_hold(self) -> str:
        return ""

    def dpkg_selections(self) -> str:
        return "bash\tinstall\n"

    def systemd_enabled(self) -> str:
        return "sysbackup.timer enabled enabled\n"

    def dpkg_verify(self) -> str:
        self.verify_calls += 1
        return self.verify_output


class _FakeRunner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = list(argv)
        self.calls.append(cmd)
        if cmd[0] == "rsync":
            return CommandResult(0, b">f+++++++++ etc/ok\n\nNumber of files: 1\n", b"")
        return CommandResult(0, b"", b"")


class TestParseNowTimestamp:
    def test_valid_z_offset_and_microsecond_truncation(self) -> None:
        assert parse_now_timestamp("2026-12-19T05:17:00Z") == datetime(
            2026, 12, 19, 5, 17, 0, tzinfo=UTC
        )
        assert parse_now_timestamp("2026-12-20T05:17:42.987654+08:00") == datetime(
            2026, 12, 19, 21, 17, 42, tzinfo=UTC
        )
        assert parse_now_timestamp("2026-12-19 05:17:00-05:00") == datetime(
            2026, 12, 19, 10, 17, 0, tzinfo=UTC
        )

    @pytest.mark.parametrize(
        "bad_now",
        [
            "",
            "2026-12-19",  # date-only
            "2026-12-19T05:17:00",  # naive
            " 2026-12-19T05:17:00Z",  # leading space
            "2026-12-19T05:17:00Z\n",  # trailing newline
            "not-a-timestamp",
            "2026-02-29T00:00:00Z",
            "9999-12-31T23:59:59-05:00",
        ],
    )
    def test_invalid_naive_or_date_only_now_rejected(self, bad_now: str) -> None:
        with pytest.raises(ConfigError):
            parse_now_timestamp(bad_now)


class TestCliSubprocess:
    def test_help_and_usage_errors(self, tmp_path: Path) -> None:
        help_res = _run_cli_subprocess(["--help"])
        assert help_res.returncode == EXIT_OK
        assert "--config" in help_res.stdout

        missing_cfg_flag = _run_cli_subprocess(["--dry-run"])
        assert missing_cfg_flag.returncode == EXIT_CONFIG

        bad_flag = _run_cli_subprocess(["--config", str(tmp_path / "x.toml"), "--unknown"])
        assert bad_flag.returncode == EXIT_CONFIG

    def test_config_and_now_errors_exit_2(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        cfg = _write_toml(tmp_path / "config.toml", src, dest)

        # Missing config file
        res_missing = _run_cli_subprocess(["--config", str(tmp_path / "nope.toml")])
        assert res_missing.returncode == EXIT_CONFIG

        # Malformed config file
        bad_cfg = tmp_path / "bad.toml"
        bad_cfg.write_text("[paths\nbroken", encoding="utf-8")
        res_bad = _run_cli_subprocess(["--config", str(bad_cfg)])
        assert res_bad.returncode == EXIT_CONFIG

        # Naive, date-only, and garbage --now
        for bad_now in ("2026-12-19T05:17:00", "2026-12-19", "garbage"):
            res_now = _run_cli_subprocess(
                ["--config", str(cfg), "--dry-run", "--now", bad_now]
            )
            assert res_now.returncode == EXIT_CONFIG

    def test_dry_run_via_sp_subprocess_prints_report_and_makes_zero_writes(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        cfg = _write_toml(tmp_path / "config.toml", src, dest)

        res = _run_cli_subprocess(
            [
                "--config",
                str(cfg),
                "--dry-run",
                "--now",
                "2026-12-20T05:17:00.999999+08:00",
                "--log-level",
                "debug",
            ]
        )
        assert res.returncode == EXIT_OK
        assert not dest.exists()
        assert "Snapshot ID: 2026-12-19_211700Z" in res.stdout
        assert "Verify Decision: RunVerify (initial)" in res.stdout
        assert "Rsync Filter Rules (" in res.stdout
        assert "- /var/backups/system-state/***" in res.stdout
        assert "Simulated Retention Plan:" in res.stdout
        assert "Keep (1): 2026-12-19_211700Z" in res.stdout
        assert "Wall clock overridden via --now: 2026-12-19T21:17:00+00:00" in res.stderr
        assert "Dry-run rsync filter:" in res.stderr

    def test_held_lock_returns_exit_75(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        dest.mkdir(mode=0o700)
        cfg = _write_toml(tmp_path / "config.toml", src, dest)

        with BackupLock(dest / LOCK_FILENAME):
            res = _run_cli_subprocess(["--config", str(cfg), "--now", "2026-12-19T05:17:00Z"])
        assert res.returncode == EXIT_LOCK_BUSY
        assert "Lock busy" in res.stderr

    def test_runtime_error_non_reflink_tmpfs_returns_exit_1(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        probe_src = tmp_path / "probe_src"
        probe_dst = tmp_path / "probe_dst"
        probe_src.write_bytes(b"x")
        cp_check = subprocess.run(
            ["cp", "--reflink=always", "--", str(probe_src), str(probe_dst)],
            capture_output=True,
            check=False,
        )
        if cp_check.returncode == 0:
            pytest.skip("tmp_path supports reflink; cannot simulate non-reflink failure")

        cfg = _write_toml(tmp_path / "config.toml", src, dest)
        res = _run_cli_subprocess(["--config", str(cfg), "--now", "2026-12-19T05:17:00Z"])
        assert res.returncode == EXIT_ERROR
        assert "Backup failed" in res.stderr

    def test_permissive_dest_root_returns_exit_1_regardless_of_filesystem(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest_0755"
        dest.mkdir(mode=0o755)
        os.chmod(dest, 0o755)
        cfg = _write_toml(tmp_path / "config.toml", src, dest)

        res = _run_cli_subprocess(["--config", str(cfg), "--now", "2026-12-19T05:17:00Z"])
        assert res.returncode == EXIT_ERROR
        assert "Backup failed" in res.stderr
        assert "0700" in res.stderr


class TestFormatDryRunReport:
    def test_format_dry_run_report_populated(self) -> None:
        s_future = SnapshotId.parse("2026-12-25_051700Z")
        s_now = SnapshotId.parse("2026-12-19_051700Z")
        s_old = SnapshotId.parse("2026-12-01_051700Z")
        report = DryRunReport(
            snapshot_id=s_now,
            verify_decision=SkipVerify("recent"),
            modified_usr_files=("/usr/share/foo/bar.conf",),
            filter_rules=("- /var/backups/system-state/***", "+ /usr/"),
            prune_plan=PrunePlan(
                keep=(s_future, s_now),
                prune=(s_old,),
                future_protected=(s_future,),
            ),
        )
        rendered = format_dry_run_report(report)
        assert "Snapshot ID: 2026-12-19_051700Z" in rendered
        assert "Verify Decision: SkipVerify (recent)" in rendered
        assert "Modified /usr files (1):" in rendered
        assert "  /usr/share/foo/bar.conf" in rendered
        assert "Keep (2): 2026-12-25_051700Z, 2026-12-19_051700Z" in rendered
        assert "Prune (1): 2026-12-01_051700Z" in rendered
        assert "Future Protected (1): 2026-12-25_051700Z" in rendered


class TestCliInProcessVerifyAndLogging:
    def test_verify_modes_and_log_levels(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        cfg = _write_toml(tmp_path / "config.toml", src, dest)

        # 1. --verify skip at --log-level warning -> suppresses INFO, keeps WARNING override notice
        probe1 = _FakeProbe()
        rc1 = main(
            [
                "--config",
                str(cfg),
                "--verify",
                "skip",
                "--now",
                "2026-12-19T05:17:00Z",
                "--log-level",
                "warning",
            ],
            runner=_FakeRunner(),
            probe=probe1,
        )
        assert rc1 == EXIT_OK
        assert probe1.verify_calls == 0
        err1 = capsys.readouterr().err
        assert "[WARNING]" in err1
        assert "[INFO]" not in err1

        # 2. --verify force at --log-level debug -> runs probe and logs DEBUG commands/filters
        probe2 = _FakeProbe()
        rc2 = main(
            [
                "--config",
                str(cfg),
                "--verify",
                "force",
                "--now",
                "2026-12-19T06:17:00Z",
                "--log-level",
                "debug",
            ],
            runner=_FakeRunner(),
            probe=probe2,
        )
        assert rc2 == EXIT_OK
        assert probe2.verify_calls == 1
        err2 = capsys.readouterr().err
        assert "[DEBUG]" in err2
        assert "[INFO]" in err2
        assert "Running rsync:" in err2

        # 3. --verify auto at --log-level info -> skips recent verify, logs INFO without DEBUG
        probe3 = _FakeProbe()
        rc3 = main(
            [
                "--config",
                str(cfg),
                "--verify",
                "auto",
                "--now",
                "2026-12-19T07:17:00Z",
                "--log-level",
                "info",
            ],
            runner=_FakeRunner(),
            probe=probe3,
        )
        assert rc3 == EXIT_OK
        assert probe3.verify_calls == 0
        err3 = capsys.readouterr().err
        assert "[INFO]" in err3
        assert "[DEBUG]" not in err3

    def test_configure_logging_does_not_duplicate_handlers_and_unexpected_exception_returns_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        configure_logging("info")
        configure_logging("debug")
        pkg_logger = logging.getLogger("sysbackup")
        assert len(pkg_logger.handlers) == 1

        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        cfg = _write_toml(tmp_path / "config.toml", src, dest)

        class _ExplodingRunner:
            def run(
                self,
                argv: Sequence[str],
                *,
                env: Mapping[str, str] | None = None,
            ) -> CommandResult:
                raise RuntimeError("unexpected boom")

        rc = main(
            ["--config", str(cfg), "--now", "2026-12-19T05:17:00Z"],
            runner=_ExplodingRunner(),
            probe=_FakeProbe(),
        )
        assert rc == EXIT_ERROR
        assert "Unexpected internal error" in capsys.readouterr().err
