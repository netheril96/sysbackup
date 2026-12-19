"""Unit tests for sysbackup.domain types, invariants, and constants."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import assert_never
from zoneinfo import ZoneInfo

import pytest

import sysbackup
from sysbackup.domain import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_LOCK_BUSY,
    EXIT_OK,
    IN_PROGRESS_DIRNAME,
    LATEST_SYMLINK,
    LOCK_FILENAME,
    MANIFEST_META_SCHEMA_VERSION,
    MANIFEST_REL_DIR,
    STATE_DIRNAME,
    VERIFY_STATE_FILENAME,
    VERIFY_STATE_SCHEMA_VERSION,
    BackupConfig,
    BackupError,
    CommandError,
    ConfigError,
    IntegrityError,
    LockBusyError,
    ParseError,
    PrunePlan,
    ReflinkUnsupportedError,
    RetentionPolicy,
    RunVerify,
    SkipVerify,
    SnapshotCollisionError,
    SnapshotId,
    StateError,
    VerifiedChange,
    VerifyDecision,
    VerifyMode,
    VerifyState,
    validate_modified_usr_path,
)


def _make_config(
    *,
    source_root: Path = Path("/"),
    dest_root: Path = Path("/ext/Backup/debian-root"),
    tz: ZoneInfo | None = None,
    retention: RetentionPolicy | None = None,
    verify_weekday: int = 6,
    excludes: tuple[str, ...] = ("/proc/***", "/tmp/***"),
) -> BackupConfig:
    return BackupConfig(
        source_root=source_root,
        dest_root=dest_root,
        timezone=tz or ZoneInfo("Asia/Shanghai"),
        retention=retention or RetentionPolicy(daily=7, weekly=4, monthly=6),
        verify_weekday=verify_weekday,
        excludes=excludes,
    )


class TestConstantsAndExceptions:
    def test_package_version_and_constants(self) -> None:
        assert sysbackup.__version__ == "0.1.0"
        assert PurePosixPath("var/backups/system-state") == MANIFEST_REL_DIR
        assert LOCK_FILENAME == ".lock"
        assert STATE_DIRNAME == ".state"
        assert VERIFY_STATE_FILENAME == "verify_state.json"
        assert IN_PROGRESS_DIRNAME == ".in-progress"
        assert LATEST_SYMLINK == "latest"
        assert VERIFY_STATE_SCHEMA_VERSION == 1
        assert MANIFEST_META_SCHEMA_VERSION == 1
        assert EXIT_OK == 0
        assert EXIT_ERROR == 1
        assert EXIT_CONFIG == 2
        assert EXIT_LOCK_BUSY == 75

    @pytest.mark.parametrize(
        "exc_cls",
        [
            ConfigError,
            LockBusyError,
            ReflinkUnsupportedError,
            IntegrityError,
            SnapshotCollisionError,
            StateError,
            ParseError,
            CommandError,
        ],
    )
    def test_exception_hierarchy_inherits_backup_error(
        self, exc_cls: type[BackupError]
    ) -> None:
        assert issubclass(exc_cls, BackupError)
        assert issubclass(exc_cls, Exception)
        err = exc_cls("boom")
        assert isinstance(err, BackupError)
        assert str(err) == "boom"


class TestSnapshotId:
    @pytest.mark.parametrize(
        ("raw", "expected_ts"),
        [
            (
                "2026-12-19_051700Z",
                datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC),
            ),
            (
                "2024-02-29_235959Z",
                datetime(2024, 2, 29, 23, 59, 59, tzinfo=UTC),
            ),
            (
                "0001-01-01_000000Z",
                datetime(1, 1, 1, 0, 0, 0, tzinfo=UTC),
            ),
            (
                "9999-12-31_235959Z",
                datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
            ),
        ],
    )
    def test_parse_valid_and_boundary_ids(self, raw: str, expected_ts: datetime) -> None:
        snap = SnapshotId.parse(raw)
        assert snap.timestamp == expected_ts
        assert snap.timestamp.tzinfo is UTC
        assert snap.name == raw
        assert str(snap) == raw

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "2026-02-29_000000Z",  # non-leap year Feb 29
            "2026-13-01_000000Z",  # month 13
            "2026-00-01_000000Z",  # month 00
            "2026-01-32_000000Z",  # day 32
            "2026-01-01_240000Z",  # hour 24
            "2026-01-01_250000Z",  # hour 25
            "2026-01-01_006000Z",  # minute 60
            "2026-01-01_000060Z",  # second 60
            "0000-01-01_000000Z",  # year 0000
            "٢٠٢٦-12-19_051700Z",  # Arabic-Indic Unicode digits
            "2026-12-19_051700Z\n",  # trailing newline
            " 2026-12-19_051700Z",  # leading space
            "2026-12-19_051700Z ",  # trailing space
            "2026-12-19_051700z",  # lowercase z
            "2026-12-19T051700Z",  # wrong separator
            "2026-12-19_05:17:00Z",  # colons
            "2026-12-19_051700",  # missing Z
            "2026-12-19_051700+00:00",  # offset instead of Z
        ],
    )
    def test_parse_rejects_invalid_strings(self, raw: str) -> None:
        with pytest.raises(ParseError, match="Invalid snapshot ID"):
            SnapshotId.parse(raw)

    def test_from_datetime_normalizes_offset_and_truncates_microseconds(self) -> None:
        shanghai_ts = datetime(
            2026, 12, 20, 5, 17, 42, 987654, tzinfo=ZoneInfo("Asia/Shanghai")
        )
        snap = SnapshotId.from_datetime(shanghai_ts)
        assert snap.timestamp == datetime(2026, 12, 19, 21, 17, 42, tzinfo=UTC)
        assert snap.timestamp.microsecond == 0
        assert snap.name == "2026-12-19_211742Z"

        utc_zone_ts = datetime(2026, 1, 1, 0, 0, 0, 500, tzinfo=ZoneInfo("UTC"))
        assert SnapshotId.from_datetime(utc_zone_ts).name == "2026-01-01_000000Z"

    def test_from_datetime_rejects_naive_datetime(self) -> None:
        naive = datetime(2026, 12, 19, 5, 17, 0)
        with pytest.raises(ValueError, match="timezone-aware"):
            SnapshotId.from_datetime(naive)

    def test_direct_constructor_enforces_utc_whole_seconds(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            SnapshotId(datetime(2026, 12, 19, 5, 17, 0))
        with pytest.raises(ValueError, match="UTC"):
            SnapshotId(datetime(2026, 12, 19, 5, 17, 0, tzinfo=ZoneInfo("Asia/Shanghai")))
        with pytest.raises(ValueError, match="UTC"):
            SnapshotId(
                datetime(2026, 12, 19, 5, 17, 0, tzinfo=timezone(timedelta(0), "CUSTOM"))
            )
        with pytest.raises(ValueError, match="whole-second"):
            SnapshotId(datetime(2026, 12, 19, 5, 17, 0, 1, tzinfo=UTC))

    def test_total_ordering_equality_hash_and_immutability(self) -> None:
        s1 = SnapshotId.parse("2026-12-18_051700Z")
        s2 = SnapshotId.parse("2026-12-19_051700Z")
        s2_dup = SnapshotId.from_datetime(
            datetime(2026, 12, 19, 13, 17, 0, tzinfo=timezone(timedelta(hours=8)))
        )

        assert s1 < s2
        assert s1 <= s2
        assert s2 > s1
        assert s2 >= s1
        assert s2 == s2_dup
        assert hash(s2) == hash(s2_dup)
        assert len({s1, s2, s2_dup}) == 2
        assert sorted([s2, s1]) == [s1, s2]

        with pytest.raises(FrozenInstanceError):
            s1.timestamp = datetime(2026, 1, 1, tzinfo=UTC)  # type: ignore[misc]


class TestRetentionAndPrunePlan:
    def test_retention_policy_valid_and_immutable(self) -> None:
        policy = RetentionPolicy(daily=7, weekly=4, monthly=6)
        assert (policy.daily, policy.weekly, policy.monthly) == (7, 4, 6)
        min_policy = RetentionPolicy(daily=1, weekly=1, monthly=1)
        assert (min_policy.daily, min_policy.weekly, min_policy.monthly) == (1, 1, 1)
        with pytest.raises(FrozenInstanceError):
            policy.daily = 10  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("daily", "weekly", "monthly"),
        [
            (0, 4, 6),
            (7, 0, 6),
            (7, 4, 0),
            (-1, 4, 6),
            (7, -2, 6),
            (7, 4, -3),
            (True, 4, 6),
            (7, False, 6),
            (7, 4, True),
        ],
    )
    def test_retention_policy_rejects_bool_zero_and_negative(
        self, daily: int, weekly: int, monthly: int
    ) -> None:
        with pytest.raises(ConfigError, match="positive int"):
            RetentionPolicy(daily=daily, weekly=weekly, monthly=monthly)

    def test_prune_plan_valid_and_frozen(self) -> None:
        s1 = SnapshotId.parse("2026-12-19_051700Z")
        s2 = SnapshotId.parse("2026-12-18_051700Z")
        s_future = SnapshotId.parse("2026-12-20_051700Z")

        empty = PrunePlan(keep=(), prune=(), future_protected=())
        assert empty.keep == ()

        plan = PrunePlan(keep=(s_future, s1), prune=(s2,), future_protected=(s_future,))
        assert plan.keep == (s_future, s1)
        assert plan.prune == (s2,)
        assert plan.future_protected == (s_future,)
        with pytest.raises(FrozenInstanceError):
            plan.keep = ()  # type: ignore[misc]

    def test_prune_plan_rejects_duplicates_and_prune_overlap(self) -> None:
        s1 = SnapshotId.parse("2026-12-19_051700Z")
        s2 = SnapshotId.parse("2026-12-18_051700Z")

        with pytest.raises(ValueError, match="keep must not contain duplicates"):
            PrunePlan(keep=(s1, s1), prune=(), future_protected=())
        with pytest.raises(ValueError, match="prune must not contain duplicates"):
            PrunePlan(keep=(), prune=(s2, s2), future_protected=())
        with pytest.raises(ValueError, match="future_protected must not contain duplicates"):
            PrunePlan(keep=(), prune=(), future_protected=(s1, s1))
        with pytest.raises(ValueError, match="overlaps"):
            PrunePlan(keep=(s1,), prune=(s1,), future_protected=())
        with pytest.raises(ValueError, match="overlaps"):
            PrunePlan(keep=(), prune=(s1,), future_protected=(s1,))


class TestVerifyTypes:
    def test_verify_mode_exhaustive_match(self) -> None:
        def describe(mode: VerifyMode) -> str:
            match mode:
                case VerifyMode.AUTO:
                    return "auto"
                case VerifyMode.FORCE:
                    return "force"
                case VerifyMode.SKIP:
                    return "skip"
            assert_never(mode)

        assert [describe(m) for m in VerifyMode] == ["auto", "force", "skip"]

    def test_verify_decision_and_verified_change(self) -> None:
        for run_reason in ("forced", "initial", "overdue", "scheduled_weekday"):
            decision: VerifyDecision = RunVerify(run_reason)
            assert isinstance(decision, RunVerify)
            assert decision.reason == run_reason

        for skip_reason in ("skipped", "clock_regressed", "recent"):
            decision = SkipVerify(skip_reason)
            assert isinstance(decision, SkipVerify)
            assert decision.reason == skip_reason

        for attr in (" ", "c", "d", "g", "l", "r"):
            vc = VerifiedChange(status="?M5??????", attr=attr, path="/usr/share/foo")
            assert vc.attr == attr
            assert vc.path == "/usr/share/foo"

    @pytest.mark.parametrize(
        "bad_status",
        [
            "",
            "?M5?????",  # 8 chars
            "?M5???????",  # 10 chars
            "?M5??????\n",
            "?M5?????- ",
            "????????!",
            "????????٢",
        ],
    )
    def test_verified_change_rejects_invalid_status(self, bad_status: str) -> None:
        with pytest.raises(ParseError, match="Invalid dpkg verify status"):
            VerifiedChange(status=bad_status, attr=" ", path="/usr/share/foo")

    @pytest.mark.parametrize("bad_attr", ["", "x", "cc", "\t", "\n", "C"])
    def test_verified_change_rejects_invalid_attr(self, bad_attr: str) -> None:
        with pytest.raises(ParseError, match="Invalid dpkg verify attr"):
            VerifiedChange(status="?M5??????", attr=bad_attr, path="/usr/share/foo")

    def test_verified_change_rejects_invalid_path(self) -> None:
        with pytest.raises(ParseError, match="modified /usr path"):
            VerifiedChange(status="?M5??????", attr="c", path="/etc/sudoers")

    def test_verify_state_validation(self) -> None:
        empty_state = VerifyState(
            schema_version=1,
            last_verify_date=date(2026, 12, 19),
            modified_usr_files=(),
            dpkg_verify_output="",
        )
        assert empty_state.modified_usr_files == ()
        assert empty_state.dpkg_verify_output == ""

        state = VerifyState(
            schema_version=1,
            last_verify_date=date(2026, 12, 19),
            modified_usr_files=("/usr/share/foo/bar.conf",),
            dpkg_verify_output="?M5??????   /usr/share/foo/bar.conf\n",
        )
        assert state.schema_version == 1

        with pytest.raises(StateError, match="schema_version"):
            VerifyState(
                schema_version=2,
                last_verify_date=date(2026, 12, 19),
                modified_usr_files=(),
                dpkg_verify_output="",
            )

        with pytest.raises(StateError, match="schema_version"):
            VerifyState(
                schema_version=True,
                last_verify_date=date(2026, 12, 19),
                modified_usr_files=(),
                dpkg_verify_output="",
            )

        with pytest.raises(StateError, match="last_verify_date"):
            VerifyState(
                schema_version=1,
                last_verify_date=datetime(2026, 12, 19, 5, 17, tzinfo=UTC),
                modified_usr_files=(),
                dpkg_verify_output="",
            )

    @pytest.mark.parametrize(
        "valid_path",
        [
            "/usr/local2/foo",
            "/usr/foo",
            "/usr/share/my file/..hidden",
        ],
    )
    def test_validate_modified_usr_path_accepts_valid_paths(self, valid_path: str) -> None:
        assert validate_modified_usr_path(valid_path) == valid_path

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "/etc/hosts",
            "/usr/",
            "/usr",
            "/usr/.",
            "/usr/local",
            "/usr/local/",
            "/usr/local/bin/tool",
            "/usr/share/foo/",
            "/usr/share/./foo",
            "//usr/share/foo",
            "/usr/share/../etc/passwd",
            "/usr/share/foo\x00bar",
            "/usr/share/foo\nbar",
            "/usr/share/foo\rbar",
            "/usr//share/foo",
            "usr/share/foo",
        ],
    )
    def test_validate_modified_usr_path_and_verify_state_reject_invalid_paths(
        self, bad_path: str
    ) -> None:
        with pytest.raises(StateError, match="modified /usr path"):
            validate_modified_usr_path(bad_path)
        with pytest.raises(ParseError, match="modified /usr path"):
            validate_modified_usr_path(bad_path, error_cls=ParseError)
        with pytest.raises(ConfigError, match="modified /usr path"):
            validate_modified_usr_path(bad_path, error_cls=ConfigError)
        with pytest.raises(StateError, match="modified /usr path"):
            VerifyState(
                schema_version=1,
                last_verify_date=date(2026, 12, 19),
                modified_usr_files=(bad_path,),
                dpkg_verify_output="",
            )


class TestBackupConfig:
    def test_valid_config_including_spaces_and_weekdays(self) -> None:
        root_cfg = _make_config(
            source_root=Path("/"),
            excludes=("/opt/my app/***", "/var/lib/foo..bar"),
        )
        assert root_cfg.source_root == Path("/")
        assert root_cfg.excludes == ("/opt/my app/***", "/var/lib/foo..bar")

        for weekday in range(7):
            cfg = _make_config(
                source_root=Path("/tmp/my source"),
                dest_root=Path("/tmp/my dest"),
                verify_weekday=weekday,
            )
            assert cfg.verify_weekday == weekday

    @pytest.mark.parametrize("bad_weekday", [-1, 7, True, False])
    def test_invalid_verify_weekday_rejected(self, bad_weekday: int) -> None:
        with pytest.raises(ConfigError, match="verify_weekday"):
            _make_config(verify_weekday=bad_weekday)

    @pytest.mark.parametrize(
        "bad_root",
        [
            Path("relative/path"),
            Path("/var/../etc"),
            Path("//double-slash"),
            Path("/bad\x00path"),
            Path("/bad\npath"),
            Path("/bad\rpath"),
        ],
    )
    def test_invalid_source_or_dest_root_rejected(self, bad_root: Path) -> None:
        with pytest.raises(ConfigError):
            _make_config(source_root=bad_root)
        with pytest.raises(ConfigError):
            _make_config(dest_root=bad_root)

    @pytest.mark.parametrize(
        ("source_root", "dest_root"),
        [
            (Path("/ext/backup"), Path("/ext/backup")),
            (Path("/var/lib/app"), Path("/var/lib")),
            (Path("/var/lib/app"), Path("/")),
        ],
    )
    def test_dest_root_equal_or_ancestor_of_source_root_rejected(
        self, source_root: Path, dest_root: Path
    ) -> None:
        with pytest.raises(ConfigError, match="equal or be an ancestor"):
            _make_config(source_root=source_root, dest_root=dest_root)

    def test_sibling_prefix_source_and_dest_accepted(self) -> None:
        cfg = _make_config(source_root=Path("/var/lib2"), dest_root=Path("/var/lib"))
        assert cfg.source_root == Path("/var/lib2")
        assert cfg.dest_root == Path("/var/lib")

    def test_empty_excludes_rejected(self) -> None:
        with pytest.raises(ConfigError, match="at least one"):
            _make_config(excludes=())

    @pytest.mark.parametrize(
        "bad_pattern",
        [
            "",
            " ",
            " /tmp/***",
            "\t/tmp/***",
            "/tmp/*** ",
            "/tmp/a\nb",
            "/tmp/a\rb",
            "/tmp/a\x00b",
            "/etc/../shadow",
            "../foo",
        ],
    )
    def test_invalid_exclude_pattern_rejected(self, bad_pattern: str) -> None:
        with pytest.raises(ConfigError, match="exclude pattern"):
            _make_config(excludes=(bad_pattern,))
