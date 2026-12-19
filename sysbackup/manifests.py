"""dpkg --verify parser, weekly verify policy, and system manifest writer."""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import posixpath
import re
import stat
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Protocol, assert_never

from sysbackup.domain import (
    MANIFEST_META_SCHEMA_VERSION,
    BackupError,
    CommandError,
    CommandRunner,
    IntegrityError,
    ParseError,
    RunVerify,
    SkipVerify,
    SnapshotId,
    VerifiedChange,
    VerifyDecision,
    VerifyMode,
    VerifyState,
    validate_modified_usr_path,
)

logger = logging.getLogger(__name__)

_MISSING_LINE_RE = re.compile(r"^missing   [cdglr ] (/.*)$", re.ASCII)
_STATUS_LINE_RE = re.compile(r"^([?.A-Za-z0-9]{9}) ([cdglr ]) (/.*)$", re.ASCII)
_USR_MERGE_CANDIDATES = ("bin", "sbin", "lib", "lib64")


def decide_verify(
    state: VerifyState | None,
    run_date: date,
    verify_weekday: int,
    mode: VerifyMode,
) -> VerifyDecision:
    """Decide whether weekly dpkg --verify should execute for this backup run."""
    if type(run_date) is not date:
        raise ValueError(f"run_date must be a date, got {run_date!r}")
    if type(verify_weekday) is not int or not (0 <= verify_weekday <= 6):
        raise ValueError(f"verify_weekday must be an int in 0..6, got {verify_weekday!r}")

    match mode:
        case VerifyMode.FORCE:
            return RunVerify("forced")
        case VerifyMode.SKIP:
            return SkipVerify("skipped")
        case VerifyMode.AUTO:
            if state is None:
                return RunVerify("initial")
            if state.last_verify_date > run_date:
                return SkipVerify("clock_regressed")
            if (run_date - state.last_verify_date).days >= 7:
                return RunVerify("overdue")
            if run_date.weekday() == verify_weekday and state.last_verify_date < run_date:
                return RunVerify("scheduled_weekday")
            return SkipVerify("recent")
    assert_never(mode)


def _validate_rpm_path(path: str) -> None:
    if "\x00" in path or "\n" in path or "\r" in path:
        raise ParseError(f"dpkg --verify path contains NUL or newline: {path!r}")
    if not path.startswith("/") or path.startswith("//"):
        raise ParseError(f"dpkg --verify path must be normalized absolute: {path!r}")
    if ".." in PurePosixPath(path).parts:
        raise ParseError(f"dpkg --verify path must not contain '..': {path!r}")
    if posixpath.normpath(path) != path:
        raise ParseError(f"dpkg --verify path must be normalized: {path!r}")


def parse_dpkg_verify(
    stdout: str,
    *,
    usr_merge_prefixes: tuple[str, ...] = (),
) -> tuple[VerifiedChange, ...]:
    """Parse ``dpkg --verify --verify-format=rpm`` output into modified /usr entries.

    Missing-file lines are skipped after path safety checks; malformed lines,
    traversal segments, and unnormalized paths raise ``ParseError``. Only entries
    with content (``5``) or mode/type (``M``) changes under ``/usr/`` (excluding
    ``/usr/local/``) are returned, canonicalizing Debian usr-merge aliases first.
    """
    normalized_prefixes = tuple(
        stripped for p in usr_merge_prefixes if (stripped := p.rstrip("/"))
    )
    results: list[VerifiedChange] = []
    seen: set[VerifiedChange] = set()

    for raw_line in stdout.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if not line:
            continue

        missing_match = _MISSING_LINE_RE.fullmatch(line)
        if missing_match is not None:
            missing_path = missing_match.group(1)
            if (
                "\x00" in missing_path
                or "\r" in missing_path
                or ".." in PurePosixPath(missing_path).parts
            ):
                raise ParseError(f"Unsafe path in dpkg --verify missing line: {line!r}")
            continue

        status_match = _STATUS_LINE_RE.fullmatch(line)
        if status_match is None:
            raise ParseError(f"Malformed dpkg --verify line: {line!r}")

        status, attr, path = status_match.groups()
        _validate_rpm_path(path)

        if status[1] != "M" and status[2] != "5":
            continue

        for prefix in normalized_prefixes:
            if path.startswith(prefix + "/"):
                path = "/usr" + path
                break

        if not path.startswith("/usr/") or path == "/usr/":
            continue
        if path == "/usr/local" or path.startswith("/usr/local/"):
            continue

        validated_path = validate_modified_usr_path(path, error_cls=ParseError)
        change = VerifiedChange(status=status, attr=attr, path=validated_path)
        if change not in seen:
            seen.add(change)
            results.append(change)

    return tuple(results)


def detect_usr_merge_prefixes(source_root: Path) -> tuple[str, ...]:
    """Detect Debian usr-merge top-level symlinks under source_root."""
    prefixes: list[str] = []
    for name in _USR_MERGE_CANDIDATES:
        candidate = source_root / name
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(candidate).rstrip("/")
            if target in {f"usr/{name}", f"/usr/{name}"}:
                prefixes.append(f"/{name}")
    return tuple(prefixes)


class SystemProbe(Protocol):
    """Narrow interface for collecting Debian package, systemd, and verify state."""

    def apt_manual(self) -> str: ...

    def apt_hold(self) -> str: ...

    def dpkg_selections(self) -> str: ...

    def systemd_enabled(self) -> str: ...

    def dpkg_verify(self) -> str: ...


class SubprocessSystemProbe:
    """SystemProbe implementation composing CommandRunner with LC_ALL=C."""

    def __init__(self, runner: CommandRunner) -> None:
        self._runner = runner

    def _run_text(self, argv: tuple[str, ...]) -> str:
        result = self._runner.run(argv, env={"LC_ALL": "C"})
        if result.returncode != 0:
            stderr_msg = result.stderr.decode("utf-8", errors="replace").strip()
            raise CommandError(
                f"Command {list(argv)!r} failed with exit code {result.returncode}: {stderr_msg}"
            )
        if result.stderr:
            stderr_msg = result.stderr.decode("utf-8", errors="replace").strip()
            if stderr_msg:
                logger.warning("Command %r emitted stderr on exit 0: %s", list(argv), stderr_msg)
        try:
            return result.stdout.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CommandError(
                f"Command {list(argv)!r} emitted non-UTF-8 stdout: {exc}"
            ) from exc

    def apt_manual(self) -> str:
        return self._run_text(("apt-mark", "showmanual"))

    def apt_hold(self) -> str:
        return self._run_text(("apt-mark", "showhold"))

    def dpkg_selections(self) -> str:
        return self._run_text(("dpkg", "--get-selections"))

    def systemd_enabled(self) -> str:
        return self._run_text(
            ("systemctl", "list-unit-files", "--state=enabled", "--no-pager", "--no-legend")
        )

    def dpkg_verify(self) -> str:
        return self._run_text(("dpkg", "--verify", "--verify-format=rpm"))


@dataclass(frozen=True)
class SnapshotManifests:
    """Collected system manifests and metadata for a single snapshot."""

    snapshot_id: SnapshotId
    run_timestamp: datetime
    elapsed_seconds: float
    rsync_exit_code: int
    verify_ran: bool
    last_verify_date: date | None
    apt_manual: str
    apt_hold: str
    dpkg_selections: str
    systemd_enabled: str
    dpkg_verify: str
    rsync_changes: str

    def __post_init__(self) -> None:
        if self.run_timestamp.tzinfo is None or self.run_timestamp.utcoffset() is None:
            raise ValueError("SnapshotManifests.run_timestamp must be timezone-aware")
        if self.last_verify_date is not None and type(self.last_verify_date) is not date:
            raise ValueError("SnapshotManifests.last_verify_date must be a date or None")
        if type(self.verify_ran) is not bool:
            raise ValueError("SnapshotManifests.verify_ran must be a bool")
        if self.verify_ran and self.last_verify_date is None:
            raise ValueError("SnapshotManifests.last_verify_date is required when verify_ran=True")
        if (
            isinstance(self.elapsed_seconds, bool)
            or not math.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds < 0.0
        ):
            raise ValueError(
                f"SnapshotManifests.elapsed_seconds must be finite and >= 0, "
                f"got {self.elapsed_seconds!r}"
            )
        if type(self.rsync_exit_code) is not int or self.rsync_exit_code < 0:
            raise ValueError(
                f"SnapshotManifests.rsync_exit_code must be a non-negative int, "
                f"got {self.rsync_exit_code!r}"
            )


def _ensure_real_directory(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise BackupError(f"Failed to create manifest directory {path}: {exc}") from exc
        return
    except OSError as exc:
        raise BackupError(f"Failed to stat manifest directory {path}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise IntegrityError(f"Manifest directory is not a real directory: {path}")


def _write_regular_file_nofollow(target: Path, data: bytes) -> None:
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise BackupError(f"Failed to stat manifest file {target}: {exc}") from exc
    else:
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise IntegrityError(f"Manifest file target is not a regular file: {target}")

    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.EISDIR}:
            raise IntegrityError(f"Manifest file target is unsafe: {target}: {exc}") from exc
        raise BackupError(f"Failed to open manifest file {target}: {exc}") from exc

    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    except OSError as exc:
        raise BackupError(f"Failed to write manifest file {target}: {exc}") from exc


def write_snapshot_manifests(manifest_dir: Path, manifests: SnapshotManifests) -> dict[str, int]:
    """Write all snapshot manifest files and manifest-meta.json into manifest_dir."""
    _ensure_real_directory(manifest_dir)

    meta_payload: dict[str, object] = {
        "schema_version": MANIFEST_META_SCHEMA_VERSION,
        "snapshot_id": manifests.snapshot_id.name,
        "run_timestamp": manifests.run_timestamp.astimezone(UTC).isoformat(),
        "elapsed_seconds": round(manifests.elapsed_seconds, 6),
        "rsync_exit_code": manifests.rsync_exit_code,
        "verify_ran": manifests.verify_ran,
        "last_verify_date": (
            manifests.last_verify_date.isoformat()
            if manifests.last_verify_date is not None
            else None
        ),
    }
    meta_text = (
        json.dumps(
            meta_payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )

    files: tuple[tuple[str, str], ...] = (
        ("apt-manual.txt", manifests.apt_manual),
        ("apt-hold.txt", manifests.apt_hold),
        ("dpkg-selections.txt", manifests.dpkg_selections),
        ("systemd-enabled.txt", manifests.systemd_enabled),
        ("dpkg-verify.txt", manifests.dpkg_verify),
        ("rsync-changes.log", manifests.rsync_changes),
        ("manifest-meta.json", meta_text),
    )

    sizes: dict[str, int] = {}
    for filename, content in files:
        encoded = content.encode("utf-8")
        _write_regular_file_nofollow(manifest_dir / filename, encoded)
        sizes[filename] = len(encoded)
    return sizes
