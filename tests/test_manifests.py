"""Unit tests for sysbackup.manifests parser, verify policy, probe, and writer."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from sysbackup.domain import (
    MANIFEST_META_SCHEMA_VERSION,
    CommandError,
    CommandResult,
    IntegrityError,
    ParseError,
    RunVerify,
    SkipVerify,
    SnapshotId,
    VerifiedChange,
    VerifyMode,
    VerifyState,
)
from sysbackup.manifests import (
    SnapshotManifests,
    SubprocessSystemProbe,
    decide_verify,
    detect_usr_merge_prefixes,
    parse_dpkg_verify,
    write_snapshot_manifests,
)


class _FakeRunner:
    def __init__(self, responses: dict[tuple[str, ...], CommandResult]) -> None:
        self._responses = responses
        self.calls: list[tuple[tuple[str, ...], dict[str, str] | None]] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        key = tuple(argv)
        self.calls.append((key, dict(env) if env is not None else None))
        return self._responses[key]


def _make_state(last_date: date) -> VerifyState:
    return VerifyState(
        schema_version=1,
        last_verify_date=last_date,
        modified_usr_files=("/usr/share/foo/bar.conf",),
        dpkg_verify_output="?M5??????   /usr/share/foo/bar.conf\n",
    )


class TestDecideVerify:
    def test_force_and_skip_override_auto_state(self) -> None:
        recent_state = _make_state(date(2026, 12, 19))
        assert decide_verify(recent_state, date(2026, 12, 19), 6, VerifyMode.FORCE) == RunVerify(
            "forced"
        )
        assert decide_verify(None, date(2026, 12, 19), 6, VerifyMode.FORCE) == RunVerify("forced")
        assert decide_verify(None, date(2026, 12, 19), 6, VerifyMode.SKIP) == SkipVerify("skipped")
        assert decide_verify(
            _make_state(date(2026, 1, 1)), date(2026, 12, 19), 6, VerifyMode.SKIP
        ) == SkipVerify("skipped")

    def test_auto_transitions(self) -> None:
        # 1. Initial run (no prior state)
        assert decide_verify(None, date(2026, 12, 19), 6, VerifyMode.AUTO) == RunVerify("initial")

        # 2. Backward clock jump takes precedence even on scheduled weekday
        future_state = _make_state(date(2026, 12, 25))
        sunday = date(2026, 12, 20)
        assert sunday.weekday() == 6
        assert decide_verify(future_state, sunday, 6, VerifyMode.AUTO) == SkipVerify(
            "clock_regressed"
        )

        # 3. Overdue boundary: 6 days -> recent; 7 days -> overdue; >7 days -> overdue
        monday = date(2026, 12, 21)
        assert decide_verify(
            _make_state(date(2026, 12, 15)), monday, 6, VerifyMode.AUTO
        ) == SkipVerify("recent")
        assert decide_verify(
            _make_state(date(2026, 12, 14)), monday, 6, VerifyMode.AUTO
        ) == RunVerify("overdue")
        assert decide_verify(
            _make_state(date(2026, 12, 1)), monday, 6, VerifyMode.AUTO
        ) == RunVerify("overdue")

        # 4. Scheduled weekday (Sunday=6): runs if last_verify_date < run_date
        assert decide_verify(
            _make_state(date(2026, 12, 19)), sunday, 6, VerifyMode.AUTO
        ) == RunVerify("scheduled_weekday")

        # 5. Already ran today on scheduled weekday -> recent
        assert decide_verify(_make_state(sunday), sunday, 6, VerifyMode.AUTO) == SkipVerify(
            "recent"
        )

    @pytest.mark.parametrize("bad_weekday", [-1, 7, True, False])
    def test_invalid_weekday_and_datetime_run_date_rejected(self, bad_weekday: int) -> None:
        with pytest.raises(ValueError, match="verify_weekday"):
            decide_verify(None, date(2026, 12, 19), bad_weekday, VerifyMode.AUTO)

        with pytest.raises(ValueError, match="run_date"):
            decide_verify(
                None,
                datetime(2026, 12, 19, 5, 17, tzinfo=UTC),
                6,
                VerifyMode.AUTO,
            )


class TestParseDpkgVerify:
    def test_empty_output_returns_empty_tuple(self) -> None:
        assert parse_dpkg_verify("") == ()
        assert parse_dpkg_verify("\n\r\n") == ()

    def test_debian_13_rpm_formats_usr_merge_and_filtering(self) -> None:
        sample = "\r\n".join(
            [
                "missing     /usr/share/doc/bash/README",
                "missing   c /etc/foo.conf",
                "missing     /usr/share/secret/file (Permission denied)",
                "????????? c /etc/sudoers",
                "?????????   /usr/share/unmodified",
                "S????UGT?   /usr/share/meta-only",
                "??5?????? c /etc/nftables.conf",
                "??5??????   /usr/share/my app/café.conf",
                "?M5??????   /usr/lib/python3/dist-packages/mod.py",
                "?M???????   /usr/bin/custom-link",
                "??5??????   /usr/local/bin/mytool",
                "??5??????   /usr/local2/custom.dat",
                "??5??????   /lib/systemd/system/foo.service",
                "?M5??????   /usr/lib/systemd/system/foo.service",
                "??5??????   /lib/systemd/system/foo.service",
                "?M???????   /bin/sh",
                "??5??????   /sbin/init",
                "??5??????   /lib64/ld-linux-x86-64.so.2",
                "",
            ]
        )
        parsed = parse_dpkg_verify(
            sample,
            usr_merge_prefixes=("/bin", "/sbin", "/lib", "/lib64"),
        )
        assert parsed == (
            VerifiedChange(status="??5??????", attr=" ", path="/usr/share/my app/café.conf"),
            VerifiedChange(
                status="?M5??????",
                attr=" ",
                path="/usr/lib/python3/dist-packages/mod.py",
            ),
            VerifiedChange(status="?M???????", attr=" ", path="/usr/bin/custom-link"),
            VerifiedChange(status="??5??????", attr=" ", path="/usr/local2/custom.dat"),
            VerifiedChange(
                status="??5??????",
                attr=" ",
                path="/usr/lib/systemd/system/foo.service",
            ),
            VerifiedChange(
                status="?M5??????",
                attr=" ",
                path="/usr/lib/systemd/system/foo.service",
            ),
            VerifiedChange(status="?M???????", attr=" ", path="/usr/bin/sh"),
            VerifiedChange(status="??5??????", attr=" ", path="/usr/sbin/init"),
            VerifiedChange(
                status="??5??????",
                attr=" ",
                path="/usr/lib64/ld-linux-x86-64.so.2",
            ),
        )

    def test_usr_merge_default_empty_does_not_canonicalize_and_trailing_slash_resilient(
        self,
    ) -> None:
        line = "??5??????   /lib/systemd/system/foo.service\n"
        assert parse_dpkg_verify(line) == ()
        assert parse_dpkg_verify(line, usr_merge_prefixes=("/lib/", "")) == (
            VerifiedChange(
                status="??5??????",
                attr=" ",
                path="/usr/lib/systemd/system/foo.service",
            ),
        )

    @pytest.mark.parametrize(
        "bad_line",
        [
            "not-a-valid-line",
            "??5?????   /usr/share/short-status",  # 8 chars instead of 9
            "??5?????? x /usr/share/bad-attr",
            "??5??????   usr/share/relative",
            "??5??????   /usr/share/../etc/passwd",
            "??5??????   /usr//share/double-slash",
            "??5??????   /usr/share/./dot",
            "??5??????   /usr/share/trailing/",
            "??5??????   /usr/share/nul\x00byte",
            "??5??????   /usr/share/cr\rchar",
            "missing     /usr/share/../etc/shadow",
            "missing     /usr/share/nul\x00byte",
            "   ",
        ],
    )
    def test_malformed_or_unsafe_lines_raise_parse_error(self, bad_line: str) -> None:
        with pytest.raises(ParseError):
            parse_dpkg_verify(bad_line + "\n")


class TestDetectUsrMergePrefixes:
    def test_detects_usr_merge_symlinks_only(self, tmp_path: Path) -> None:
        (tmp_path / "usr" / "bin").mkdir(parents=True)
        (tmp_path / "usr" / "lib").mkdir(parents=True)
        (tmp_path / "opt" / "sbin").mkdir(parents=True)

        (tmp_path / "bin").symlink_to("usr/bin")
        (tmp_path / "lib").symlink_to("/usr/lib/")
        # Real directory, not a symlink -> ignored
        (tmp_path / "lib64").mkdir()
        # Symlink pointing elsewhere -> ignored
        (tmp_path / "sbin").symlink_to("/opt/sbin")

        assert detect_usr_merge_prefixes(tmp_path) == ("/bin", "/lib")


class TestSubprocessSystemProbe:
    def test_runs_exact_commands_with_lc_all_c_and_separates_stderr(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        responses = {
            ("apt-mark", "showmanual"): CommandResult(0, b"vim\ngit\n", b""),
            ("apt-mark", "showhold"): CommandResult(0, b"", b""),
            ("dpkg", "--get-selections"): CommandResult(0, b"bash\tinstall\n", b""),
            (
                "systemctl",
                "list-unit-files",
                "--state=enabled",
                "--no-pager",
                "--no-legend",
            ): CommandResult(0, b"ssh.service enabled enabled\n", b""),
            ("dpkg", "--verify", "--verify-format=rpm"): CommandResult(
                0,
                b"??5??????   /usr/share/foo\n",
                b"dpkg: warning: minor note\n",
            ),
        }
        runner = _FakeRunner(responses)
        probe = SubprocessSystemProbe(runner)

        with caplog.at_level(logging.WARNING):
            assert probe.apt_manual() == "vim\ngit\n"
            assert probe.apt_hold() == ""
            assert probe.dpkg_selections() == "bash\tinstall\n"
            assert probe.systemd_enabled() == "ssh.service enabled enabled\n"
            verify_out = probe.dpkg_verify()

        assert verify_out == "??5??????   /usr/share/foo\n"
        assert "minor note" not in verify_out
        assert "minor note" in caplog.text
        assert all(env == {"LC_ALL": "C"} for _, env in runner.calls)
        assert [argv for argv, _ in runner.calls] == list(responses.keys())

    def test_nonzero_exit_and_invalid_utf8_raise_command_error(self) -> None:
        runner_fail = _FakeRunner(
            {
                ("dpkg", "--verify", "--verify-format=rpm"): CommandResult(
                    2, b"", b"fatal dpkg error\n"
                )
            }
        )
        with pytest.raises(CommandError, match=r"exit code 2.*fatal dpkg error"):
            SubprocessSystemProbe(runner_fail).dpkg_verify()

        runner_bad_utf8 = _FakeRunner(
            {("apt-mark", "showmanual"): CommandResult(0, b"\xff\xfe", b"")}
        )
        with pytest.raises(CommandError, match="non-UTF-8"):
            SubprocessSystemProbe(runner_bad_utf8).apt_manual()


class TestWriteSnapshotManifests:
    def test_writes_all_manifest_files_and_metadata_with_and_without_verify_date(
        self, tmp_path: Path
    ) -> None:
        snap_id = SnapshotId.parse("2026-12-19_051700Z")
        manifest_dir = tmp_path / "var" / "backups" / "system-state"

        manifests = SnapshotManifests(
            snapshot_id=snap_id,
            run_timestamp=snap_id.timestamp,
            elapsed_seconds=12.3456789,
            rsync_exit_code=24,
            verify_ran=True,
            last_verify_date=date(2026, 12, 19),
            apt_manual="git\n",
            apt_hold="linux-image-amd64\n",
            dpkg_selections="bash\tinstall\n",
            systemd_enabled="sysbackup.timer enabled enabled\n",
            dpkg_verify="?M5??????   /usr/share/foo\n",
            rsync_changes=">f+++++++++ etc/test.conf\n",
        )
        sizes = write_snapshot_manifests(manifest_dir, manifests)

        expected_files = {
            "apt-manual.txt",
            "apt-hold.txt",
            "dpkg-selections.txt",
            "systemd-enabled.txt",
            "dpkg-verify.txt",
            "rsync-changes.log",
            "manifest-meta.json",
        }
        assert set(sizes.keys()) == expected_files
        assert {p.name for p in manifest_dir.iterdir()} == expected_files
        for name, size in sizes.items():
            assert (manifest_dir / name).stat().st_size == size

        meta = json.loads((manifest_dir / "manifest-meta.json").read_text(encoding="utf-8"))
        assert meta == {
            "schema_version": MANIFEST_META_SCHEMA_VERSION,
            "snapshot_id": "2026-12-19_051700Z",
            "run_timestamp": "2026-12-19T05:17:00+00:00",
            "elapsed_seconds": 12.345679,
            "rsync_exit_code": 24,
            "verify_ran": True,
            "last_verify_date": "2026-12-19",
        }

        # Initial run with --verify skip: empty dpkg-verify.txt and last_verify_date: null
        skip_dir = tmp_path / "skip_snap" / "var" / "backups" / "system-state"
        skip_manifests = SnapshotManifests(
            snapshot_id=snap_id,
            run_timestamp=snap_id.timestamp,
            elapsed_seconds=1.5,
            rsync_exit_code=0,
            verify_ran=False,
            last_verify_date=None,
            apt_manual="",
            apt_hold="",
            dpkg_selections="",
            systemd_enabled="",
            dpkg_verify="",
            rsync_changes="",
        )
        write_snapshot_manifests(skip_dir, skip_manifests)
        assert (skip_dir / "dpkg-verify.txt").read_text(encoding="utf-8") == ""
        skip_meta = json.loads((skip_dir / "manifest-meta.json").read_text(encoding="utf-8"))
        assert skip_meta["verify_ran"] is False
        assert skip_meta["last_verify_date"] is None

    def test_invalid_snapshot_manifests_invariants_rejected(self) -> None:
        snap_id = SnapshotId.parse("2026-12-19_051700Z")
        base_kwargs = {
            "snapshot_id": snap_id,
            "run_timestamp": snap_id.timestamp,
            "elapsed_seconds": 1.0,
            "rsync_exit_code": 0,
            "verify_ran": False,
            "last_verify_date": None,
            "apt_manual": "",
            "apt_hold": "",
            "dpkg_selections": "",
            "systemd_enabled": "",
            "dpkg_verify": "",
            "rsync_changes": "",
        }

        with pytest.raises(ValueError, match="timezone-aware"):
            SnapshotManifests(**{**base_kwargs, "run_timestamp": datetime(2026, 12, 19, 5, 17)})  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="last_verify_date must be a date or None"):
            SnapshotManifests(
                **{  # type: ignore[arg-type]
                    **base_kwargs,
                    "last_verify_date": datetime(2026, 12, 19, 5, 17, tzinfo=UTC),
                }
            )

        with pytest.raises(ValueError, match="verify_ran must be a bool"):
            SnapshotManifests(**{**base_kwargs, "verify_ran": 1})  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="last_verify_date is required"):
            SnapshotManifests(
                **{**base_kwargs, "verify_ran": True, "last_verify_date": None}  # type: ignore[arg-type]
            )

        for bad_elapsed in (True, -0.1, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="elapsed_seconds"):
                SnapshotManifests(**{**base_kwargs, "elapsed_seconds": bad_elapsed})  # type: ignore[arg-type]

        for bad_exit in (True, -1):
            with pytest.raises(ValueError, match="rsync_exit_code"):
                SnapshotManifests(**{**base_kwargs, "rsync_exit_code": bad_exit})  # type: ignore[arg-type]

    def test_symlink_and_non_dir_manifest_targets_fail_closed_with_integrity_error(
        self, tmp_path: Path
    ) -> None:
        snap_id = SnapshotId.parse("2026-12-19_051700Z")
        manifests = SnapshotManifests(
            snapshot_id=snap_id,
            run_timestamp=snap_id.timestamp,
            elapsed_seconds=1.0,
            rsync_exit_code=0,
            verify_ran=False,
            last_verify_date=None,
            apt_manual="git\n",
            apt_hold="",
            dpkg_selections="",
            systemd_enabled="",
            dpkg_verify="",
            rsync_changes="",
        )

        # 1. manifest_dir is a symlink
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link_dir = tmp_path / "link"
        link_dir.symlink_to(real_dir)
        with pytest.raises(IntegrityError, match="not a real directory"):
            write_snapshot_manifests(link_dir, manifests)

        # 2. manifest_dir is a regular file
        file_dir = tmp_path / "regular_file"
        file_dir.write_text("not a dir", encoding="utf-8")
        with pytest.raises(IntegrityError, match="not a real directory"):
            write_snapshot_manifests(file_dir, manifests)

        # 3. target file inside manifest_dir is a symlink (must not overwrite target!)
        tampered_dir = tmp_path / "tampered"
        tampered_dir.mkdir()
        victim = tmp_path / "victim.txt"
        victim.write_text("precious", encoding="utf-8")
        (tampered_dir / "apt-manual.txt").symlink_to(victim)
        with pytest.raises(IntegrityError, match="not a regular file"):
            write_snapshot_manifests(tampered_dir, manifests)
        assert victim.read_text(encoding="utf-8") == "precious"
