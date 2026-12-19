"""Decoupled unit and contract tests for sysbackup.snapshot.BackupEngine."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from sysbackup.domain import (
    IN_PROGRESS_DIRNAME,
    LATEST_SYMLINK,
    LOCK_FILENAME,
    MANIFEST_REL_DIR,
    STATE_DIRNAME,
    VERIFY_STATE_FILENAME,
    BackupConfig,
    BackupError,
    CommandError,
    CommandResult,
    ConfigError,
    IntegrityError,
    ReflinkUnsupportedError,
    RetentionPolicy,
    RunVerify,
    SkipVerify,
    SnapshotCollisionError,
    SnapshotId,
    VerifyMode,
)
from sysbackup.snapshot import BackupEngine, BackupLock, DryRunReport, safe_rmtree
from sysbackup.state import load_verify_state, save_verify_state

SHANGHAI = ZoneInfo("Asia/Shanghai")


class _FakeProbe:
    def __init__(self, verify_output: str = "") -> None:
        self.verify_output = verify_output
        self.verify_calls = 0
        self.manifest_calls = 0

    def apt_manual(self) -> str:
        self.manifest_calls += 1
        return "git\n"

    def apt_hold(self) -> str:
        self.manifest_calls += 1
        return ""

    def dpkg_selections(self) -> str:
        self.manifest_calls += 1
        return "bash\tinstall\n"

    def systemd_enabled(self) -> str:
        self.manifest_calls += 1
        return "sysbackup.timer enabled enabled\n"

    def dpkg_verify(self) -> str:
        self.verify_calls += 1
        return self.verify_output


class _FakeRunner:
    def __init__(
        self,
        *,
        reflink_rc: int = 0,
        cp_rc: int = 0,
        rsync_result: CommandResult | None = None,
    ) -> None:
        self.reflink_rc = reflink_rc
        self.cp_rc = cp_rc
        self.rsync_result = rsync_result or CommandResult(
            0,
            b">f+++++++++ etc/test.conf\n\nNumber of files: 1\n",
            b"",
        )
        self.calls: list[list[str]] = []
        self.captured_filter_texts: list[str] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = list(argv)
        self.calls.append(cmd)
        if cmd[0] == "cp" and "-T" not in cmd:
            stderr = b"reflink probe error\n" if self.reflink_rc else b""
            return CommandResult(self.reflink_rc, b"", stderr)
        if cmd[0] == "cp" and "-T" in cmd:
            if self.cp_rc == 0:
                src = Path(cmd[-2])
                dst = Path(cmd[-1])
                dst.mkdir(parents=True, exist_ok=True)
                for item in src.iterdir():
                    if item.is_dir() and not item.is_symlink():
                        (dst / item.name).mkdir(exist_ok=True)
            return CommandResult(self.cp_rc, b"", b"cp failed\n" if self.cp_rc else b"")
        if cmd[0] == "rsync":
            for arg in cmd:
                if arg.startswith("--filter=merge "):
                    filter_path = Path(arg.removeprefix("--filter=merge "))
                    self.captured_filter_texts.append(filter_path.read_text(encoding="utf-8"))
            return self.rsync_result
        raise AssertionError(f"Unexpected command: {cmd}")


def _make_config(source_root: Path, dest_root: Path, *, daily: int = 7) -> BackupConfig:
    return BackupConfig(
        source_root=source_root,
        dest_root=dest_root,
        timezone=SHANGHAI,
        retention=RetentionPolicy(daily=daily, weekly=4, monthly=6),
        verify_weekday=6,
        excludes=("/var/cache/***", "/var/tmp/***"),
    )


class TestBackupEngineContracts:
    def test_verify_day_then_non_verify_day_skips_probe_but_keeps_manifest_and_filters(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        (src / "usr" / "share" / "app").mkdir(parents=True)
        (src / "usr" / "share" / "app" / "present.conf").write_text("ok", encoding="utf-8")
        # Broken replacement symlink in /usr must still pass os.path.lexists()
        (src / "usr" / "share" / "app" / "broken-link").symlink_to("/nonexistent/target")
        dest = tmp_path / "dest"

        verify_out = (
            "??5??????   /usr/share/app/present.conf\n"
            "?M???????   /usr/share/app/broken-link\n"
            "??5??????   /usr/share/app/vanished.conf\n"
        )
        probe = _FakeProbe(verify_output=verify_out)
        runner = _FakeRunner()
        clock_val = [datetime(2026, 12, 19, 5, 17, 0, tzinfo=SHANGHAI)]
        mono = [100.0]

        def next_mono() -> float:
            mono[0] += 0.25
            return mono[0]

        engine = BackupEngine(
            _make_config(src, dest),
            runner,
            probe,
            clock=lambda: clock_val[0],
            monotonic_clock=next_mono,
            euid=lambda: 1000,
        )

        # Day 1: initial run -> executes dpkg_verify
        res1 = engine.run(VerifyMode.AUTO)
        assert probe.verify_calls == 1
        assert isinstance(res1.verify_decision, RunVerify)
        assert res1.verify_decision.reason == "initial"
        assert res1.modified_usr_files == (
            "/usr/share/app/broken-link",
            "/usr/share/app/present.conf",
        )
        assert "+ /usr/share/app/broken-link" in runner.captured_filter_texts[0]
        assert "+ /usr/share/app/present.conf" in runner.captured_filter_texts[0]
        assert "vanished.conf" not in runner.captured_filter_texts[0]
        assert (res1.snapshot_path / MANIFEST_REL_DIR / "dpkg-verify.txt").read_text(
            encoding="utf-8"
        ) == verify_out

        # Day 2 (Monday, <7d after Saturday Dec 19 -> Wait: Dec 20 is Sunday=6!
        # Let's run 2 hours later on Dec 19 so AUTO skips as "recent"):
        clock_val[0] = datetime(2026, 12, 19, 12, 0, 0, tzinfo=SHANGHAI)
        res2 = engine.run(VerifyMode.AUTO)
        assert probe.verify_calls == 1  # NOT called on non-verify run!
        assert isinstance(res2.verify_decision, SkipVerify)
        assert res2.verify_decision.reason == "recent"
        assert (res2.snapshot_path / MANIFEST_REL_DIR / "dpkg-verify.txt").read_text(
            encoding="utf-8"
        ) == verify_out
        meta2 = json.loads(
            (res2.snapshot_path / MANIFEST_REL_DIR / "manifest-meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert meta2["verify_ran"] is False
        assert meta2["last_verify_date"] == "2026-12-19"
        # Confirm cp -a -T --reflink=always was called to clone Day 1
        assert any(cmd[0] == "cp" and "-T" in cmd for cmd in runner.calls)

    def test_initial_verify_skip_writes_empty_manifest_and_leaves_no_state(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        probe = _FakeProbe(verify_output="??5??????   /usr/share/foo\n")
        runner = _FakeRunner()
        engine = BackupEngine(
            _make_config(src, dest),
            runner,
            probe,
            clock=lambda: datetime(2026, 12, 19, 5, 17, 0, tzinfo=SHANGHAI),
            euid=lambda: 1000,
        )

        res = engine.run(VerifyMode.SKIP)
        assert probe.verify_calls == 0
        assert res.verify_decision == SkipVerify("skipped")
        assert res.modified_usr_files == ()
        assert (res.snapshot_path / MANIFEST_REL_DIR / "dpkg-verify.txt").read_text(
            encoding="utf-8"
        ) == ""
        meta = json.loads(
            (res.snapshot_path / MANIFEST_REL_DIR / "manifest-meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert meta["verify_ran"] is False
        assert meta["last_verify_date"] is None
        assert load_verify_state(dest) is None
        assert not (dest / STATE_DIRNAME / VERIFY_STATE_FILENAME).exists()

    def test_timezone_boundary_triggers_sunday_verify_in_shanghai(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        dest.mkdir(mode=0o700)
        # Prior verify ran Saturday 2026-12-19
        from sysbackup.domain import VerifyState

        save_verify_state(
            dest,
            VerifyState(
                schema_version=1,
                last_verify_date=date(2026, 12, 19),
                modified_usr_files=(),
                dpkg_verify_output="",
            ),
        )

        probe = _FakeProbe(verify_output="")
        runner = _FakeRunner()
        # 2026-12-19T21:17:00Z == Sunday 2026-12-20 05:17:00+08:00 in Asia/Shanghai
        utc_ts = datetime(2026, 12, 19, 21, 17, 0, tzinfo=UTC)
        engine = BackupEngine(
            _make_config(src, dest),
            runner,
            probe,
            clock=lambda: utc_ts,
            euid=lambda: 1000,
        )

        res = engine.run(VerifyMode.AUTO)
        assert probe.verify_calls == 1
        assert res.verify_decision == RunVerify("scheduled_weekday")
        saved = load_verify_state(dest)
        assert saved is not None
        assert saved.last_verify_date == date(2026, 12, 20)

    def test_rsync_exit_24_non_utf8_and_info_truncation(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"

        itemized_lines = [
            f">f+++++++++ etc/file_{i:03d}_\xff.conf".encode("latin-1") for i in range(205)
        ]
        stats_lines = [b"", b"Number of files: 205", b"Total file size: 12,345 bytes"]
        raw_stdout = b"\n".join(itemized_lines + stats_lines) + b"\n"
        runner = _FakeRunner(
            rsync_result=CommandResult(24, raw_stdout, b"file vanished: /tmp/transient\n")
        )
        probe = _FakeProbe()
        engine = BackupEngine(
            _make_config(src, dest),
            runner,
            probe,
            clock=lambda: datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC),
            euid=lambda: 1000,
        )

        with caplog.at_level(logging.INFO, logger="sysbackup.snapshot"):
            res = engine.run(VerifyMode.AUTO)

        assert res.rsync_exit_code == 24
        changes_log = (res.snapshot_path / MANIFEST_REL_DIR / "rsync-changes.log").read_text(
            encoding="utf-8"
        )
        assert "etc/file_204_\ufffd.conf" in changes_log
        assert "Number of files: 205" in changes_log
        assert "[stderr]" in changes_log
        assert "... (5 more lines; see " in caplog.text
        assert "etc/file_199_" in caplog.text
        assert "etc/file_200_" not in caplog.text
        assert "Number of files: 205" in caplog.text

        meta = json.loads(
            (res.snapshot_path / MANIFEST_REL_DIR / "manifest-meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert meta["rsync_exit_code"] == 24

        # At DEBUG, all 205 itemized lines are logged without truncation
        caplog.clear()
        runner_dbg = _FakeRunner(rsync_result=CommandResult(0, raw_stdout, b""))
        engine_dbg = BackupEngine(
            _make_config(src, dest),
            runner_dbg,
            probe,
            clock=lambda: datetime(2026, 12, 20, 5, 17, 0, tzinfo=UTC),
            euid=lambda: 1000,
        )
        with caplog.at_level(logging.DEBUG, logger="sysbackup.snapshot"):
            engine_dbg.run(VerifyMode.AUTO)
        assert "etc/file_204_" in caplog.text
        assert "more lines; see" not in caplog.text

    def test_rsync_exit_23_fails_closed_without_publish_latest_state_or_prune(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        probe = _FakeProbe()
        runner_ok = _FakeRunner()
        t = [datetime(2026, 12, 18, 5, 17, 0, tzinfo=UTC)]
        engine_ok = BackupEngine(
            _make_config(src, dest, daily=1),
            runner_ok,
            probe,
            clock=lambda: t[0],
            euid=lambda: 1000,
        )
        snap1 = engine_ok.run(VerifyMode.AUTO)
        state_before = load_verify_state(dest)

        # Day 2 fails with rsync exit 23
        t[0] = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)
        runner_fail = _FakeRunner(
            rsync_result=CommandResult(23, b"", b"rsync: read error\n")
        )
        engine_fail = BackupEngine(
            _make_config(src, dest, daily=1),
            runner_fail,
            probe,
            clock=lambda: t[0],
            euid=lambda: 1000,
        )
        with pytest.raises(CommandError, match="exit code 23"):
            engine_fail.run(VerifyMode.FORCE)

        assert os.readlink(dest / LATEST_SYMLINK) == snap1.snapshot_id.name
        assert snap1.snapshot_path.is_dir()
        assert not (dest / "2026-12-19_051700Z").exists()
        assert (dest / IN_PROGRESS_DIRNAME).is_dir()
        assert load_verify_state(dest) == state_before

    def test_post_publish_prune_failure_keeps_new_snapshot_published(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        probe = _FakeProbe()
        runner = _FakeRunner()
        t = [datetime(2026, 12, 18, 5, 17, 0, tzinfo=UTC)]
        engine = BackupEngine(
            _make_config(src, dest, daily=1),
            runner,
            probe,
            clock=lambda: t[0],
            euid=lambda: 1000,
        )
        snap1 = engine.run(VerifyMode.AUTO)

        def fail_rmtree(path: Path) -> None:
            raise BackupError(f"simulated prune failure on {path}")

        monkeypatch.setattr("sysbackup.snapshot.safe_rmtree", fail_rmtree)
        t[0] = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)
        with pytest.raises(BackupError, match="simulated prune failure"):
            engine.run(VerifyMode.AUTO)

        # New snapshot remains published and latest points to it
        assert (dest / "2026-12-19_051700Z").is_dir()
        assert os.readlink(dest / LATEST_SYMLINK) == "2026-12-19_051700Z"
        assert snap1.snapshot_path.is_dir()

    def test_overlapping_dest_root_on_same_st_dev_and_missing_parent_fail_fast(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        probe = _FakeProbe()
        runner = _FakeRunner()

        # Case 1: dest_root does not exist yet inside src (same st_dev)
        engine_nested = BackupEngine(
            _make_config(src, src / "backups"),
            runner,
            probe,
            euid=lambda: 1000,
        )
        with pytest.raises(ConfigError, match="same filesystem"):
            engine_nested.run()

        # Case 2: dest_root exists inside src (same st_dev)
        existing_nested = src / "existing_dest"
        existing_nested.mkdir(mode=0o700)
        engine_existing = BackupEngine(
            _make_config(src, existing_nested),
            runner,
            probe,
            euid=lambda: 1000,
        )
        with pytest.raises(ConfigError, match="same filesystem"):
            engine_existing.run()

        # Case 3: missing dest_root parent
        engine_missing_parent = BackupEngine(
            _make_config(src, tmp_path / "no_such_parent" / "dest"),
            runner,
            probe,
            euid=lambda: 1000,
        )
        with pytest.raises(ConfigError, match="parent directory does not exist"):
            engine_missing_parent.run()

    def test_dry_run_is_strictly_read_only_both_before_and_after_initial_backup(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        probe = _FakeProbe()
        runner = _FakeRunner()
        ts = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)
        engine = BackupEngine(
            _make_config(src, dest, daily=1),
            runner,
            probe,
            clock=lambda: ts,
            euid=lambda: 1000,
        )

        # Before initial run: dest does not exist and must NOT be created
        report1 = engine.dry_run(VerifyMode.AUTO)
        assert isinstance(report1, DryRunReport)
        assert report1.snapshot_id == SnapshotId.parse("2026-12-19_051700Z")
        assert report1.verify_decision == RunVerify("initial")
        assert report1.prune_plan.keep == (report1.snapshot_id,)
        assert report1.prune_plan.prune == ()
        assert not dest.exists()
        assert runner.calls == []
        assert probe.verify_calls == 0

        # Run real backup on Day 1
        snap1 = engine.run(VerifyMode.AUTO)
        before_entries = {p.name for p in dest.iterdir()}

        # Dry-run on Day 2: performs zero writes, predicts Day 1 prune
        ts2 = ts + timedelta(days=1)
        engine2 = BackupEngine(
            _make_config(src, dest, daily=1),
            runner,
            probe,
            clock=lambda: ts2,
            euid=lambda: 1000,
        )
        calls_before = len(runner.calls)
        report2 = engine2.dry_run(VerifyMode.AUTO)
        assert len(runner.calls) == calls_before
        assert {p.name for p in dest.iterdir()} == before_entries
        assert report2.prune_plan.keep == (SnapshotId.parse("2026-12-20_051700Z"),)
        assert report2.prune_plan.prune == (snap1.snapshot_id,)
        assert snap1.snapshot_path.is_dir()

    def test_snapshot_collision_and_reflink_unsupported_fail_fast(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        ts = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)

        # Reflink unsupported
        engine_no_reflink = BackupEngine(
            _make_config(src, dest),
            _FakeRunner(reflink_rc=1),
            _FakeProbe(),
            clock=lambda: ts,
            euid=lambda: 1000,
        )
        with pytest.raises(ReflinkUnsupportedError, match="reflink"):
            engine_no_reflink.run()
        # Probe temp files cleaned up, only .lock remains
        assert [p.name for p in dest.iterdir()] == [LOCK_FILENAME]

        # Collision with existing snapshot directory
        engine_ok = BackupEngine(
            _make_config(src, dest),
            _FakeRunner(),
            _FakeProbe(),
            clock=lambda: ts,
            euid=lambda: 1000,
        )
        engine_ok.run()
        with pytest.raises(SnapshotCollisionError, match="already exists"):
            engine_ok.run()

    def test_naive_clock_fails_fast_in_run_and_dry_run(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        engine = BackupEngine(
            _make_config(src, dest),
            _FakeRunner(),
            _FakeProbe(),
            clock=lambda: datetime(2026, 12, 19, 5, 17, 0),
            euid=lambda: 1000,
        )
        with pytest.raises(ValueError, match="timezone-aware"):
            engine.run()
        with pytest.raises(ValueError, match="timezone-aware"):
            engine.dry_run()

    def test_source_root_invalid_and_symlinked_ancestor_overlap_fail_fast(
        self, tmp_path: Path
    ) -> None:
        dest = tmp_path / "dest"
        runner = _FakeRunner()
        probe = _FakeProbe()

        # 1. nonexistent source_root
        with pytest.raises(ConfigError, match="inaccessible"):
            BackupEngine(
                _make_config(tmp_path / "missing_src", dest), runner, probe, euid=lambda: 1000
            ).run()

        # 2. regular file source_root
        file_src = tmp_path / "file_src"
        file_src.write_text("file", encoding="utf-8")
        with pytest.raises(ConfigError, match="real non-symlink directory"):
            BackupEngine(_make_config(file_src, dest), runner, probe, euid=lambda: 1000).run()

        # 3. symlink source_root
        real_src = tmp_path / "real_src"
        real_src.mkdir()
        link_src = tmp_path / "link_src"
        link_src.symlink_to(real_src)
        with pytest.raises(ConfigError, match="real non-symlink directory"):
            BackupEngine(_make_config(link_src, dest), runner, probe, euid=lambda: 1000).run()

        # 4. dest_root is ancestor of source_root via a symlinked parent directory
        real_parent = tmp_path / "real_parent"
        nested_src = real_parent / "sub" / "src"
        nested_src.mkdir(parents=True)
        alias_parent = tmp_path / "alias_parent"
        alias_parent.symlink_to(real_parent)
        aliased_src = alias_parent / "sub" / "src"
        with pytest.raises(ConfigError, match="equal or be an ancestor"):
            BackupEngine(
                _make_config(aliased_src, real_parent), runner, probe, euid=lambda: 1000
            ).run()

    def test_dest_root_ownership_and_type_integrity_checks(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        runner = _FakeRunner()
        probe = _FakeProbe()

        # Non-zero uid rejected when running as root (euid == 0)
        if os.geteuid() != 0:
            dest_owned = tmp_path / "dest_owned"
            dest_owned.mkdir(mode=0o700)
            with pytest.raises(IntegrityError, match="owned by uid 0"):
                BackupEngine(
                    _make_config(src, dest_owned), runner, probe, euid=lambda: 0
                ).run()

        # dest_root as symlink
        real_dest = tmp_path / "real_dest"
        real_dest.mkdir(mode=0o700)
        link_dest = tmp_path / "link_dest"
        link_dest.symlink_to(real_dest)
        with pytest.raises(IntegrityError, match="real non-symlink directory"):
            BackupEngine(_make_config(src, link_dest), runner, probe, euid=lambda: 1000).run()

        # dest_root as regular file
        file_dest = tmp_path / "file_dest"
        file_dest.write_text("file", encoding="utf-8")
        with pytest.raises(IntegrityError, match="real non-symlink directory"):
            BackupEngine(_make_config(src, file_dest), runner, probe, euid=lambda: 1000).run()

    def test_latest_symlink_tampering_all_modes_fail_closed(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        runner = _FakeRunner()
        probe = _FakeProbe()
        ts = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)

        def make_dest(name: str) -> Path:
            d = tmp_path / name
            d.mkdir(mode=0o700)
            return d

        def run_on(d: Path) -> None:
            BackupEngine(
                _make_config(src, d),
                runner,
                probe,
                clock=lambda: ts,
                euid=lambda: 1000,
            ).run()

        # 1. latest is a regular file
        d1 = make_dest("d1")
        (d1 / LATEST_SYMLINK).write_text("2026-12-18_051700Z", encoding="utf-8")
        with pytest.raises(IntegrityError, match="not a symlink"):
            run_on(d1)

        # 2. latest is a directory
        d2 = make_dest("d2")
        (d2 / LATEST_SYMLINK).mkdir()
        with pytest.raises(IntegrityError, match="not a symlink"):
            run_on(d2)

        # 3. multi-component target ../other
        d3 = make_dest("d3")
        (d3 / LATEST_SYMLINK).symlink_to("../2026-12-18_051700Z")
        with pytest.raises(IntegrityError, match="single relative component"):
            run_on(d3)

        # 4. invalid SnapshotId target
        d4 = make_dest("d4")
        (d4 / LATEST_SYMLINK).symlink_to("not-a-snapshot")
        with pytest.raises(IntegrityError, match="not a valid SnapshotId"):
            run_on(d4)

        # 5. dangling symlink (valid SnapshotId name, missing dir)
        d5 = make_dest("d5")
        (d5 / LATEST_SYMLINK).symlink_to("2026-12-18_051700Z")
        with pytest.raises(IntegrityError, match="missing or not a real directory"):
            run_on(d5)

        # 6. target is a symlink
        d6 = make_dest("d6")
        real_t = tmp_path / "real_t"
        real_t.mkdir()
        (d6 / "2026-12-18_051700Z").symlink_to(real_t)
        (d6 / LATEST_SYMLINK).symlink_to("2026-12-18_051700Z")
        with pytest.raises(IntegrityError, match="missing or not a real directory"):
            run_on(d6)

        # 7. target is a regular file
        d7 = make_dest("d7")
        (d7 / "2026-12-18_051700Z").write_text("file", encoding="utf-8")
        (d7 / LATEST_SYMLINK).symlink_to("2026-12-18_051700Z")
        with pytest.raises(IntegrityError, match="missing or not a real directory"):
            run_on(d7)

    def test_stale_latest_tmp_directory_fails_before_publish_and_before_clone(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        ts1 = datetime(2026, 12, 18, 5, 17, 0, tzinfo=UTC)
        ts2 = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)

        # Case A: directory at .latest.tmp before run() fails immediately
        dest_a = tmp_path / "dest_a"
        dest_a.mkdir(mode=0o700)
        (dest_a / ".latest.tmp").mkdir()
        runner_a = _FakeRunner()
        with pytest.raises(IntegrityError, match=r"\.latest\.tmp must not be a directory"):
            BackupEngine(
                _make_config(src, dest_a),
                runner_a,
                _FakeProbe(),
                clock=lambda: ts1,
                euid=lambda: 1000,
            ).run()
        assert not (dest_a / "2026-12-18_051700Z").exists()

        # Case B: directory appears at .latest.tmp during rsync -> fails before os.rename publish!
        dest_b = tmp_path / "dest_b"
        engine_b1 = BackupEngine(
            _make_config(src, dest_b),
            _FakeRunner(),
            _FakeProbe(),
            clock=lambda: ts1,
            euid=lambda: 1000,
        )
        engine_b1.run()

        class _InjectLatestTmpRunner(_FakeRunner):
            def run(
                self, argv: Sequence[str], *, env: Mapping[str, str] | None = None
            ) -> CommandResult:
                res = super().run(argv, env=env)
                if argv[0] == "rsync":
                    (dest_b / ".latest.tmp").mkdir()
                return res

        engine_b2 = BackupEngine(
            _make_config(src, dest_b),
            _InjectLatestTmpRunner(),
            _FakeProbe(),
            clock=lambda: ts2,
            euid=lambda: 1000,
        )
        with pytest.raises(IntegrityError, match=r"\.latest\.tmp must not be a directory"):
            engine_b2.run()
        assert not (dest_b / "2026-12-19_051700Z").exists()
        assert os.readlink(dest_b / LATEST_SYMLINK) == "2026-12-18_051700Z"

    def test_cp_cow_clone_failure_leaves_latest_and_state_untouched(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        dest = tmp_path / "dest"
        probe = _FakeProbe()
        ts1 = datetime(2026, 12, 18, 5, 17, 0, tzinfo=UTC)
        ts2 = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)

        engine1 = BackupEngine(
            _make_config(src, dest), _FakeRunner(), probe, clock=lambda: ts1, euid=lambda: 1000
        )
        engine1.run()
        state_before = load_verify_state(dest)

        engine2 = BackupEngine(
            _make_config(src, dest),
            _FakeRunner(cp_rc=1),
            probe,
            clock=lambda: ts2,
            euid=lambda: 1000,
        )
        with pytest.raises(CommandError, match="CoW clone"):
            engine2.run(VerifyMode.FORCE)

        assert os.readlink(dest / LATEST_SYMLINK) == "2026-12-18_051700Z"
        assert not (dest / "2026-12-19_051700Z").exists()
        assert load_verify_state(dest) == state_before

    def test_dry_run_fails_closed_on_collision_invalid_latest_and_insecure_dest(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        runner = _FakeRunner()
        probe = _FakeProbe()
        ts = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)

        def dry_run_on(d: Path) -> None:
            BackupEngine(
                _make_config(src, d),
                runner,
                probe,
                clock=lambda: ts,
                euid=lambda: 1000,
            ).dry_run()

        # 1. insecure 0755 dest_root
        d1 = tmp_path / "d1"
        d1.mkdir(mode=0o755)
        os.chmod(d1, 0o755)
        with pytest.raises(IntegrityError, match="0700"):
            dry_run_on(d1)

        # 2. invalid latest symlink
        d2 = tmp_path / "d2"
        d2.mkdir(mode=0o700)
        (d2 / LATEST_SYMLINK).symlink_to("bad-target")
        with pytest.raises(IntegrityError, match="not a valid SnapshotId"):
            dry_run_on(d2)

        # 3. snapshot collision
        d3 = tmp_path / "d3"
        d3.mkdir(mode=0o700)
        (d3 / "2026-12-19_051700Z").mkdir()
        with pytest.raises(SnapshotCollisionError, match="already exists"):
            dry_run_on(d3)


class TestSafeRmtreeAndLock:
    def test_safe_rmtree_removes_0555_0400_0000_trees_and_preserves_symlink_targets(
        self, tmp_path: Path
    ) -> None:
        if os.geteuid() == 0:
            pytest.skip("Permission-mode test requires non-root euid")

        victim_dir = tmp_path / "victim"
        victim_dir.mkdir(mode=0o555)
        victim_file = tmp_path / "victim_file.txt"
        victim_file.write_text("keep", encoding="utf-8")

        try:
            target = tmp_path / "to_remove"
            d555 = target / "d555"
            d400 = d555 / "d400"
            d000 = d400 / "d000"
            d000.mkdir(parents=True)
            (d000 / "deep.txt").write_text("deep", encoding="utf-8")
            (d400 / "mid.txt").write_text("mid", encoding="utf-8")
            (target / "link_to_dir").symlink_to(victim_dir)
            (target / "link_to_file").symlink_to(victim_file)

            os.chmod(d000, 0o000)
            os.chmod(d400, 0o400)
            os.chmod(d555, 0o555)
            os.chmod(target, 0o000)

            safe_rmtree(target)
            assert not target.exists()
            assert victim_dir.is_dir()
            assert victim_file.read_text(encoding="utf-8") == "keep"
        finally:
            if victim_dir.exists():
                os.chmod(victim_dir, 0o755)

    def test_safe_rmtree_rejects_symlink_regular_file_and_missing(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        (real_dir / "keep.txt").write_text("stay", encoding="utf-8")
        sym = tmp_path / "sym"
        sym.symlink_to(real_dir)
        reg = tmp_path / "reg"
        reg.write_text("file", encoding="utf-8")

        with pytest.raises(IntegrityError, match="non-directory or symlink"):
            safe_rmtree(sym)
        assert (real_dir / "keep.txt").read_text(encoding="utf-8") == "stay"

        with pytest.raises(IntegrityError, match="non-directory or symlink"):
            safe_rmtree(reg)

        with pytest.raises(IntegrityError, match="does not exist"):
            safe_rmtree(tmp_path / "nonexistent")

    def test_backup_lock_rejects_symlink_and_directory(self, tmp_path: Path) -> None:
        real_file = tmp_path / "real_lock_target"
        real_file.write_text("", encoding="utf-8")
        sym_lock = tmp_path / "sym.lock"
        sym_lock.symlink_to(real_file)

        with (
            pytest.raises(IntegrityError, match="symlink or directory"),
            BackupLock(sym_lock),
        ):
            pass

        dir_lock = tmp_path / "dir.lock"
        dir_lock.mkdir()
        with (
            pytest.raises(IntegrityError, match="symlink or directory"),
            BackupLock(dir_lock),
        ):
            pass
