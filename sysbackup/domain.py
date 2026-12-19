"""Core domain types, constants, and exceptions for sysbackup."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# Centralized constants
# ---------------------------------------------------------------------------

MANIFEST_REL_DIR = PurePosixPath("var/backups/system-state")
LOCK_FILENAME = ".lock"
STATE_DIRNAME = ".state"
VERIFY_STATE_FILENAME = "verify_state.json"
IN_PROGRESS_DIRNAME = ".in-progress"
LATEST_SYMLINK = "latest"

VERIFY_STATE_SCHEMA_VERSION = 1
MANIFEST_META_SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2
EXIT_LOCK_BUSY = 75

_SNAPSHOT_ID_RE = re.compile(
    r"^([0-9]{4})-([0-9]{2})-([0-9]{2})_([0-9]{2})([0-9]{2})([0-9]{2})Z$",
    re.ASCII,
)
_RPM_VERIFY_STATUS_RE = re.compile(r"^[?.A-Za-z0-9]{9}$", re.ASCII)
_RPM_VERIFY_ATTRS = frozenset({" ", "c", "d", "g", "l", "r"})

# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


class BackupError(Exception):
    """Base exception for all sysbackup failures."""


class ConfigError(BackupError):
    """Invalid or inconsistent configuration."""


class LockBusyError(BackupError):
    """Another sysbackup run already holds the destination lock."""


class ReflinkUnsupportedError(BackupError):
    """Destination filesystem does not support CoW reflinks."""


class IntegrityError(BackupError):
    """Corrupt or tampered snapshot tree, symlink, or permissions."""


class SnapshotCollisionError(BackupError):
    """Target snapshot directory already exists."""


class StateError(BackupError):
    """Corrupt or incompatible persisted verify state."""


class ParseError(BackupError):
    """Malformed external input such as SnapshotId or dpkg --verify output."""


class CommandError(BackupError):
    """External command failed or exited with an unexpected status."""


# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------


def _validate_path_string(raw: str, *, label: str, error_cls: type[BackupError]) -> None:
    if "\x00" in raw or "\n" in raw or "\r" in raw:
        raise error_cls(f"{label} contains forbidden NUL or newline characters: {raw!r}")


def validate_modified_usr_path(path: str, *, error_cls: type[BackupError] = StateError) -> str:
    """Validate an absolute normalized /usr/... path outside /usr/local/."""
    _validate_path_string(path, label="modified /usr path", error_cls=error_cls)
    if not path.startswith("/usr/") or path == "/usr/":
        raise error_cls(f"modified /usr path must be under /usr/: {path!r}")
    if path == "/usr/local" or path.startswith("/usr/local/"):
        raise error_cls(f"modified /usr path must not be under /usr/local/: {path!r}")
    if ".." in PurePosixPath(path).parts:
        raise error_cls(f"modified /usr path must not contain '..': {path!r}")
    if posixpath.normpath(path) != path:
        raise error_cls(f"modified /usr path must be normalized: {path!r}")
    return path


@dataclass(frozen=True, order=True)
class SnapshotId:
    """Immutable snapshot identifier backed by a whole-second UTC timestamp."""

    timestamp: datetime

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("SnapshotId.timestamp must be timezone-aware")
        if self.timestamp.tzinfo is not UTC:
            raise ValueError("SnapshotId.timestamp must use UTC")
        if self.timestamp.microsecond != 0:
            raise ValueError("SnapshotId.timestamp must have whole-second precision")

    @property
    def name(self) -> str:
        """Canonical directory name formatted as YYYY-MM-DD_HHMMSSZ."""
        ts = self.timestamp
        return (
            f"{ts.year:04d}-{ts.month:02d}-{ts.day:02d}_"
            f"{ts.hour:02d}{ts.minute:02d}{ts.second:02d}Z"
        )

    def __str__(self) -> str:
        return self.name

    @classmethod
    def parse(cls, raw: str) -> SnapshotId:
        """Parse a strict ASCII YYYY-MM-DD_HHMMSSZ snapshot identifier."""
        match = _SNAPSHOT_ID_RE.fullmatch(raw)
        if match is None:
            raise ParseError(f"Invalid snapshot ID format: {raw!r}")
        year, month, day, hour, minute, second = (int(group) for group in match.groups())
        try:
            ts = datetime(year, month, day, hour, minute, second, tzinfo=UTC)
        except ValueError as exc:
            raise ParseError(f"Invalid snapshot ID calendar timestamp {raw!r}: {exc}") from exc
        return cls(timestamp=ts)

    @classmethod
    def from_datetime(cls, ts: datetime) -> SnapshotId:
        """Construct a SnapshotId by normalizing a timezone-aware datetime to whole-second UTC."""
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError("SnapshotId.from_datetime requires a timezone-aware datetime")
        normalized = ts.astimezone(UTC).replace(microsecond=0)
        return cls(timestamp=normalized)


@dataclass(frozen=True)
class RetentionPolicy:
    """GFS snapshot retention bucket counts."""

    daily: int
    weekly: int
    monthly: int

    def __post_init__(self) -> None:
        for field_name, value in (
            ("daily", self.daily),
            ("weekly", self.weekly),
            ("monthly", self.monthly),
        ):
            if type(value) is not int or value <= 0:
                raise ConfigError(
                    f"RetentionPolicy.{field_name} must be a positive int, got {value!r}"
                )


@dataclass(frozen=True)
class PrunePlan:
    """Immutable result of GFS snapshot retention planning."""

    keep: tuple[SnapshotId, ...]
    prune: tuple[SnapshotId, ...]
    future_protected: tuple[SnapshotId, ...]

    def __post_init__(self) -> None:
        for group_name, group in (
            ("keep", self.keep),
            ("prune", self.prune),
            ("future_protected", self.future_protected),
        ):
            if len(set(group)) != len(group):
                raise ValueError(f"PrunePlan.{group_name} must not contain duplicates")
        overlap = set(self.prune) & (set(self.keep) | set(self.future_protected))
        if overlap:
            raise ValueError(
                f"PrunePlan.prune overlaps with keep/future_protected: {sorted(overlap)}"
            )


class VerifyMode(Enum):
    """CLI verification scheduling mode."""

    AUTO = "auto"
    FORCE = "force"
    SKIP = "skip"


@dataclass(frozen=True)
class RunVerify:
    """Decision indicating dpkg --verify should execute."""

    reason: Literal["forced", "initial", "overdue", "scheduled_weekday"]


@dataclass(frozen=True)
class SkipVerify:
    """Decision indicating dpkg --verify should be skipped."""

    reason: Literal["skipped", "clock_regressed", "recent"]


type VerifyDecision = RunVerify | SkipVerify


@dataclass(frozen=True)
class VerifyState:
    """Persisted weekly dpkg --verify state."""

    schema_version: int
    last_verify_date: date
    modified_usr_files: tuple[str, ...]
    dpkg_verify_output: str

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version != VERIFY_STATE_SCHEMA_VERSION
        ):
            raise StateError(
                f"Unsupported VerifyState schema_version: {self.schema_version!r}"
            )
        if type(self.last_verify_date) is not date:
            raise StateError(
                f"VerifyState.last_verify_date must be a date, got {self.last_verify_date!r}"
            )
        for path in self.modified_usr_files:
            validate_modified_usr_path(path, error_cls=StateError)


@dataclass(frozen=True)
class VerifiedChange:
    """Single parsed entry from dpkg --verify --verify-format=rpm."""

    status: str
    attr: str
    path: str

    def __post_init__(self) -> None:
        if _RPM_VERIFY_STATUS_RE.fullmatch(self.status) is None:
            raise ParseError(f"Invalid dpkg verify status: {self.status!r}")
        if self.attr not in _RPM_VERIFY_ATTRS:
            raise ParseError(f"Invalid dpkg verify attr: {self.attr!r}")
        validate_modified_usr_path(self.path, error_cls=ParseError)


def _validate_config_root(path: Path, *, label: str) -> None:
    raw = str(path)
    _validate_path_string(raw, label=label, error_cls=ConfigError)
    if not path.is_absolute():
        raise ConfigError(f"{label} must be an absolute path, got {raw!r}")
    if path.as_posix().startswith("//"):
        raise ConfigError(f"{label} must not start with '//': {raw!r}")
    if ".." in path.parts:
        raise ConfigError(f"{label} must not contain '..' traversal segments: {raw!r}")


def validate_exclude_pattern(pattern: str) -> None:
    """Validate a single rsync exclude pattern from configuration."""
    _validate_path_string(pattern, label="exclude pattern", error_cls=ConfigError)
    if not pattern or pattern != pattern.strip():
        raise ConfigError(
            f"exclude pattern must be non-empty without leading/trailing whitespace: {pattern!r}"
        )
    if ".." in PurePosixPath(pattern).parts:
        raise ConfigError(f"exclude pattern must not contain '..': {pattern!r}")


@dataclass(frozen=True)
class CommandResult:
    """Captured output and exit status from an external subprocess."""

    returncode: int
    stdout: bytes
    stderr: bytes


class CommandRunner(Protocol):
    """Narrow subprocess execution seam for external commands."""

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        """Execute argv without a shell, merging optional env onto os.environ.

        ``env`` acts as an overlay on top of the inherited process environment
        (preserving ``PATH`` and other standard variables unless overridden).
        """
        ...


@dataclass(frozen=True)
class BackupConfig:
    """Validated sysbackup runtime configuration."""

    source_root: Path
    dest_root: Path
    timezone: ZoneInfo
    retention: RetentionPolicy
    verify_weekday: int
    excludes: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_config_root(self.source_root, label="source_root")
        _validate_config_root(self.dest_root, label="dest_root")
        if self.source_root.is_relative_to(self.dest_root):
            raise ConfigError(
                f"dest_root ({self.dest_root}) must not equal or be an ancestor of "
                f"source_root ({self.source_root})"
            )
        if type(self.verify_weekday) is not int or not (0 <= self.verify_weekday <= 6):
            raise ConfigError(
                f"verify_weekday must be an integer in 0..6, got {self.verify_weekday!r}"
            )
        if not self.excludes:
            raise ConfigError("excludes must contain at least one pattern")
        for pattern in self.excludes:
            validate_exclude_pattern(pattern)
