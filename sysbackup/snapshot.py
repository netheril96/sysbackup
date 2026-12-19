"""XFS CoW reflink snapshot engine, process lock, and subprocess runner."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import logging
import os
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import TracebackType

from sysbackup.domain import (
    IN_PROGRESS_DIRNAME,
    LATEST_SYMLINK,
    LOCK_FILENAME,
    MANIFEST_REL_DIR,
    STATE_DIRNAME,
    VERIFY_STATE_SCHEMA_VERSION,
    BackupConfig,
    BackupError,
    CommandError,
    CommandResult,
    CommandRunner,
    ConfigError,
    IntegrityError,
    LockBusyError,
    ParseError,
    PrunePlan,
    ReflinkUnsupportedError,
    RunVerify,
    SnapshotCollisionError,
    SnapshotId,
    VerifyDecision,
    VerifyMode,
    VerifyState,
)
from sysbackup.filters import build_rsync_filters, render_rsync_filter_file
from sysbackup.manifests import (
    SnapshotManifests,
    SystemProbe,
    decide_verify,
    detect_usr_merge_prefixes,
    parse_dpkg_verify,
    write_snapshot_manifests,
)
from sysbackup.retention import plan_gfs_prune
from sysbackup.state import load_verify_state, save_verify_state

logger = logging.getLogger("sysbackup.snapshot")

_INFO_ITEMIZED_LINE_LIMIT = 200
_CONTROL_NAMES = frozenset(
    {
        LOCK_FILENAME,
        STATE_DIRNAME,
        IN_PROGRESS_DIRNAME,
        LATEST_SYMLINK,
        ".latest.tmp",
    }
)
_TEMP_PREFIXES = (".filter-", ".reflink-")


def _default_clock() -> datetime:
    return datetime.now(UTC)


def _lstat_optional(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise IntegrityError(f"Failed to lstat {path}: {exc}") from exc


def _fsync_dir_nofollow(dir_path: Path) -> None:
    flags = os.O_RDONLY | os.O_NOFOLLOW
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    fd = os.open(dir_path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _make_tree_writable_nofollow(root: Path) -> None:
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        st = os.lstat(current)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            continue
        mode = stat.S_IMODE(st.st_mode)
        if (mode & 0o700) != 0o700:
            os.chmod(current, mode | 0o700)
        with os.scandir(current) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))


def safe_rmtree(path: Path) -> None:
    """Safely remove a real non-symlink directory, fixing read-only dir modes."""
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise IntegrityError(f"Directory to remove does not exist: {path}") from exc
    except OSError as exc:
        raise BackupError(f"Failed to stat directory {path}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise IntegrityError(f"Refusing to remove non-directory or symlink: {path}")

    try:
        _make_tree_writable_nofollow(path)
        shutil.rmtree(path)
    except OSError as exc:
        raise BackupError(f"Failed to remove directory {path}: {exc}") from exc


class SubprocessRunner:
    """CommandRunner implementation using subprocess.run with shell=False and LC_ALL=C."""

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        merged_env = os.environ.copy()
        merged_env["LC_ALL"] = "C"
        if env is not None:
            merged_env.update(env)
        try:
            completed = subprocess.run(
                list(argv),
                shell=False,
                capture_output=True,
                env=merged_env,
                check=False,
            )
        except OSError as exc:
            raise CommandError(f"Failed to execute {list(argv)!r}: {exc}") from exc
        return CommandResult(
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )


class BackupLock:
    """Non-blocking exclusive flock guard on a persistent lock file (never unlinked)."""

    def __init__(self, lock_path: Path) -> None:
        self._lock_path = lock_path
        self._fd: int | None = None

    def __enter__(self) -> BackupLock:
        try:
            fd = os.open(
                self._lock_path,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
            )
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.EISDIR}:
                raise IntegrityError(
                    f"Lock path is a symlink or directory: {self._lock_path}"
                ) from exc
            raise BackupError(f"Failed to open lock file {self._lock_path}: {exc}") from exc

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise IntegrityError(f"Lock path is not a regular file: {self._lock_path}")
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise LockBusyError(
                f"Another sysbackup process holds lock {self._lock_path}"
            ) from exc
        except OSError as exc:
            os.close(fd)
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}:
                raise LockBusyError(
                    f"Another sysbackup process holds lock {self._lock_path}"
                ) from exc
            raise BackupError(f"Failed to acquire lock {self._lock_path}: {exc}") from exc
        except BaseException:
            os.close(fd)
            raise

        self._fd = fd
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


@dataclass(frozen=True)
class BackupRunResult:
    """Structured summary of a completed backup run."""

    snapshot_id: SnapshotId
    snapshot_path: Path
    verify_decision: VerifyDecision
    modified_usr_files: tuple[str, ...]
    rsync_exit_code: int
    prune_plan: PrunePlan
    elapsed_seconds: float


@dataclass(frozen=True)
class DryRunReport:
    """Strictly read-only simulation report produced by BackupEngine.dry_run."""

    snapshot_id: SnapshotId
    verify_decision: VerifyDecision
    modified_usr_files: tuple[str, ...]
    filter_rules: tuple[str, ...]
    prune_plan: PrunePlan


def _split_rsync_output(stdout_text: str) -> tuple[list[str], list[str]]:
    lines = stdout_text.splitlines()
    for idx, line in enumerate(lines):
        if line.startswith("Number of files:"):
            itemized = [ln for ln in lines[:idx] if ln]
            stats = lines[idx:]
            return itemized, stats
    return [ln for ln in lines if ln], []


class BackupEngine:
    """Orchestrates XFS CoW reflink backups, system manifests, and GFS pruning."""

    def __init__(
        self,
        config: BackupConfig,
        runner: CommandRunner,
        probe: SystemProbe,
        clock: Callable[[], datetime] = _default_clock,
        monotonic_clock: Callable[[], float] = time.monotonic,
        euid: Callable[[], int] = os.geteuid,
    ) -> None:
        self._config = config
        self._runner = runner
        self._probe = probe
        self._clock = clock
        self._monotonic_clock = monotonic_clock
        self._euid = euid

    def _validate_source_and_overlap(self) -> os.stat_result:
        source_root = self._config.source_root
        dest_root = self._config.dest_root

        try:
            src_st = os.lstat(source_root)
        except OSError as exc:
            raise ConfigError(f"source_root is inaccessible ({source_root}): {exc}") from exc

        if stat.S_ISLNK(src_st.st_mode) or not stat.S_ISDIR(src_st.st_mode):
            raise ConfigError(f"source_root must be a real non-symlink directory: {source_root}")

        resolved_src = Path(os.path.realpath(source_root))
        resolved_dest = Path(os.path.realpath(dest_root))
        if source_root.is_relative_to(dest_root) or resolved_src.is_relative_to(resolved_dest):
            raise ConfigError(
                f"dest_root ({dest_root}) must not equal or be an ancestor of "
                f"source_root ({source_root})"
            )

        dest_parent = dest_root.parent
        try:
            parent_st = os.stat(dest_parent)
        except OSError as exc:
            raise ConfigError(
                f"dest_root parent directory does not exist ({dest_parent}): {exc}"
            ) from exc
        if not stat.S_ISDIR(parent_st.st_mode):
            raise ConfigError(f"dest_root parent is not a directory: {dest_parent}")

        dest_st = _lstat_optional(dest_root)
        check_st = dest_st if dest_st is not None else parent_st
        if (
            dest_root.is_relative_to(source_root) or resolved_dest.is_relative_to(resolved_src)
        ) and check_st.st_dev == src_st.st_dev:
            raise ConfigError(
                f"dest_root ({dest_root}) must not reside inside source_root ({source_root}) "
                f"on the same filesystem (st_dev={src_st.st_dev})"
            )

        return src_st

    def _validate_existing_dest_root(self, dest_st: os.stat_result) -> None:
        dest_root = self._config.dest_root
        if stat.S_ISLNK(dest_st.st_mode) or not stat.S_ISDIR(dest_st.st_mode):
            raise IntegrityError(f"dest_root must be a real non-symlink directory: {dest_root}")
        if (dest_st.st_mode & 0o077) != 0:
            raise IntegrityError(
                f"dest_root permissions must be 0700 (no group/other bits), "
                f"got {oct(stat.S_IMODE(dest_st.st_mode))}: {dest_root}"
            )
        if self._euid() == 0 and dest_st.st_uid != 0:
            raise IntegrityError(
                f"dest_root must be owned by uid 0 when running as root, "
                f"got uid {dest_st.st_uid}: {dest_root}"
            )

    def _ensure_dest_root(self) -> None:
        dest_root = self._config.dest_root
        dest_st = _lstat_optional(dest_root)
        if dest_st is None:
            try:
                os.mkdir(dest_root, 0o700)
                os.chmod(dest_root, 0o700)
                _fsync_dir_nofollow(dest_root.parent)
            except OSError as exc:
                raise BackupError(f"Failed to create dest_root {dest_root}: {exc}") from exc
            logger.info("Created dest_root %s (mode 0700)", dest_root)
            return
        self._validate_existing_dest_root(dest_st)

    def _probe_reflink(self) -> None:
        dest_root = self._config.dest_root
        probe_src: Path | None = None
        probe_dst: Path | None = None
        t_start = self._monotonic_clock()
        try:
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=dest_root,
                    prefix=".reflink-probe-",
                    suffix=".src",
                    delete=False,
                ) as tmp:
                    probe_src = Path(tmp.name)
                    tmp.write(b"sysbackup-xfs-reflink-probe\n")
                    tmp.flush()
            except OSError as exc:
                raise BackupError(
                    f"Failed to create reflink probe file in {dest_root}: {exc}"
                ) from exc
            probe_dst = probe_src.with_suffix(".dst")
            argv = ["cp", "--reflink=always", "--", str(probe_src), str(probe_dst)]
            logger.debug("Running reflink probe: %s", argv)
            res = self._runner.run(argv)
            elapsed_ms = (self._monotonic_clock() - t_start) * 1000.0
            if res.returncode != 0:
                stderr_msg = res.stderr.decode("utf-8", errors="replace").strip()
                raise ReflinkUnsupportedError(
                    f"Destination {dest_root} does not support cp --reflink=always "
                    f"(exit {res.returncode}): {stderr_msg}"
                )
            logger.info("Reflink probe succeeded on %s (%.1f ms)", dest_root, elapsed_ms)
        finally:
            if probe_dst is not None:
                with contextlib.suppress(OSError):
                    probe_dst.unlink()
            if probe_src is not None:
                with contextlib.suppress(OSError):
                    probe_src.unlink()

    def _validate_latest_symlink(self) -> SnapshotId | None:
        dest_root = self._config.dest_root
        latest_path = dest_root / LATEST_SYMLINK
        st = _lstat_optional(latest_path)
        if st is None:
            return None
        if not stat.S_ISLNK(st.st_mode):
            raise IntegrityError(f"{latest_path} exists and is not a symlink")
        try:
            raw_target = os.readlink(latest_path)
        except OSError as exc:
            raise IntegrityError(f"Failed to readlink {latest_path}: {exc}") from exc

        if "/" in raw_target or raw_target in {"", ".", ".."}:
            raise IntegrityError(
                f"latest symlink target must be a single relative component, got {raw_target!r}"
            )
        try:
            target_id = SnapshotId.parse(raw_target)
        except ParseError as exc:
            raise IntegrityError(
                f"latest symlink target is not a valid SnapshotId: {raw_target!r}"
            ) from exc

        target_dir = dest_root / target_id.name
        target_st = _lstat_optional(target_dir)
        if target_st is None or stat.S_ISLNK(target_st.st_mode) or not stat.S_ISDIR(
            target_st.st_mode
        ):
            raise IntegrityError(
                f"latest symlink target is missing or not a real directory: {target_dir}"
            )
        return target_id

    def _discover_snapshots(self) -> list[SnapshotId]:
        dest_root = self._config.dest_root
        found: list[SnapshotId] = []
        for entry in sorted(dest_root.iterdir(), key=lambda p: p.name):
            name = entry.name
            if name in _CONTROL_NAMES or name.startswith(_TEMP_PREFIXES):
                continue
            try:
                snap_id = SnapshotId.parse(name)
            except ParseError:
                continue
            st = _lstat_optional(entry)
            if st is None:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise IntegrityError(f"Snapshot entry is not a real directory: {entry}")
            found.append(snap_id)
        return found

    def _filter_existing_usr_paths(
        self, candidates: Sequence[str]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        source_root = self._config.source_root
        existing: list[str] = []
        skipped: list[str] = []
        for path_str in candidates:
            rel = path_str.lstrip("/")
            if os.path.lexists(source_root / rel):
                existing.append(path_str)
            else:
                skipped.append(path_str)
        return tuple(existing), tuple(skipped)

    def _log_startup(
        self,
        snapshot_id: SnapshotId,
        run_time: datetime,
        verify_mode: VerifyMode,
        *,
        dry_run: bool,
    ) -> None:
        local_dt = run_time.astimezone(self._config.timezone)
        logger.info(
            "Starting sysbackup%s: snapshot=%s utc=%s local=%s (%s) source=%s dest=%s "
            "retention=(daily=%d, weekly=%d, monthly=%d) verify_weekday=%d verify_mode=%s",
            " [DRY-RUN]" if dry_run else "",
            snapshot_id.name,
            run_time.isoformat(),
            local_dt.isoformat(),
            self._config.timezone.key,
            self._config.source_root,
            self._config.dest_root,
            self._config.retention.daily,
            self._config.retention.weekly,
            self._config.retention.monthly,
            self._config.verify_weekday,
            verify_mode.value,
        )

    def _log_rsync_output(
        self,
        rsync_stdout: str,
        rsync_stderr: str,
        returncode: int,
        changes_log_path: Path,
    ) -> None:
        itemized, stats = _split_rsync_output(rsync_stdout)
        logger.info(
            "rsync finished (exit=%d, itemized_changes=%d)",
            returncode,
            len(itemized),
        )
        if returncode == 24:
            logger.warning(
                "rsync exited with code 24 (some transient source files vanished during transfer)"
            )
        if rsync_stderr.strip():
            logger.warning("rsync stderr: %s", rsync_stderr.strip())

        if logger.isEnabledFor(logging.DEBUG):
            for line in itemized:
                logger.debug("rsync item: %s", line)
        else:
            for line in itemized[:_INFO_ITEMIZED_LINE_LIMIT]:
                logger.info("rsync item: %s", line)
            if len(itemized) > _INFO_ITEMIZED_LINE_LIMIT:
                extra = len(itemized) - _INFO_ITEMIZED_LINE_LIMIT
                logger.info(
                    "... (%d more lines; see %s)",
                    extra,
                    changes_log_path,
                )

        for stat_line in stats:
            if stat_line:
                logger.info("rsync stats: %s", stat_line)

    def _log_prune_plan(self, plan: PrunePlan, *, dry_run: bool) -> None:
        if plan.future_protected:
            logger.warning(
                "Backward clock skew detected: %d future-dated snapshot(s) protected: %s",
                len(plan.future_protected),
                ", ".join(s.name for s in plan.future_protected),
            )
        logger.info(
            "GFS retention plan%s: keep=%d [%s], prune=%d [%s]",
            " (simulated)" if dry_run else "",
            len(plan.keep),
            ", ".join(s.name for s in plan.keep),
            len(plan.prune),
            ", ".join(s.name for s in plan.prune),
        )

    def _cleanup_stale_latest_tmp(self, dest_root: Path) -> None:
        latest_tmp = dest_root / ".latest.tmp"
        tmp_st = _lstat_optional(latest_tmp)
        if tmp_st is not None:
            if not stat.S_ISLNK(tmp_st.st_mode) and stat.S_ISDIR(tmp_st.st_mode):
                raise IntegrityError(
                    f"Stale .latest.tmp must not be a directory: {latest_tmp}"
                )
            try:
                latest_tmp.unlink()
            except OSError as exc:
                raise BackupError(f"Failed to remove stale {latest_tmp}: {exc}") from exc

    def run(self, verify_mode: VerifyMode = VerifyMode.AUTO) -> BackupRunResult:
        """Execute an atomic CoW snapshot backup, manifest write, and GFS prune."""
        snapshot_id = SnapshotId.from_datetime(self._clock())
        run_time = snapshot_id.timestamp
        t0 = self._monotonic_clock()
        dest_root = self._config.dest_root

        self._log_startup(snapshot_id, run_time, verify_mode, dry_run=False)
        self._validate_source_and_overlap()
        self._ensure_dest_root()

        with BackupLock(dest_root / LOCK_FILENAME):
            self._probe_reflink()

            latest_id = self._validate_latest_symlink()
            if latest_id is None:
                logger.info(
                    "No existing 'latest' snapshot found; performing initial baseline backup"
                )
            else:
                logger.info("Resolved latest snapshot: %s", latest_id.name)

            snapshot_dir = dest_root / snapshot_id.name
            if _lstat_optional(snapshot_dir) is not None:
                raise SnapshotCollisionError(
                    f"Target snapshot already exists: {snapshot_dir}"
                )

            in_progress = dest_root / IN_PROGRESS_DIRNAME
            ip_st = _lstat_optional(in_progress)
            if ip_st is not None:
                if stat.S_ISLNK(ip_st.st_mode) or not stat.S_ISDIR(ip_st.st_mode):
                    raise IntegrityError(
                        f"Stale {IN_PROGRESS_DIRNAME} is not a real directory: {in_progress}"
                    )
                logger.warning("Cleaning up stale %s directory from interrupted run", in_progress)
                safe_rmtree(in_progress)

            self._cleanup_stale_latest_tmp(dest_root)

            prior_state = load_verify_state(dest_root)
            run_date = run_time.astimezone(self._config.timezone).date()
            decision = decide_verify(
                prior_state, run_date, self._config.verify_weekday, verify_mode
            )
            logger.info("Verify decision: %s (reason=%s)", type(decision).__name__, decision.reason)

            new_state: VerifyState | None = None
            if isinstance(decision, RunVerify):
                t_verify = self._monotonic_clock()
                verify_stdout = self._probe.dpkg_verify()
                usr_prefixes = detect_usr_merge_prefixes(self._config.source_root)
                changes = parse_dpkg_verify(verify_stdout, usr_merge_prefixes=usr_prefixes)
                all_usr_paths = tuple(sorted({c.path for c in changes}))
                verify_elapsed = self._monotonic_clock() - t_verify
                logger.info(
                    "dpkg --verify completed in %.2fs: %d modified /usr path(s) detected: %s",
                    verify_elapsed,
                    len(all_usr_paths),
                    ", ".join(all_usr_paths) if all_usr_paths else "(none)",
                )
                effective_verify_date: date | None = run_date
                effective_verify_output = verify_stdout
                new_state = VerifyState(
                    schema_version=VERIFY_STATE_SCHEMA_VERSION,
                    last_verify_date=run_date,
                    modified_usr_files=all_usr_paths,
                    dpkg_verify_output=verify_stdout,
                )
            elif prior_state is not None:
                all_usr_paths = prior_state.modified_usr_files
                effective_verify_date = prior_state.last_verify_date
                effective_verify_output = prior_state.dpkg_verify_output
                logger.info(
                    "Reusing persisted verify state from %s (%d modified /usr path(s))",
                    prior_state.last_verify_date.isoformat(),
                    len(all_usr_paths),
                )
            else:
                all_usr_paths = ()
                effective_verify_date = None
                effective_verify_output = ""
                logger.info(
                    "Skipping initial dpkg --verify; writing empty dpkg-verify.txt and "
                    "leaving verify state uncreated"
                )

            existing_usr_paths, skipped_usr_paths = self._filter_existing_usr_paths(all_usr_paths)
            if skipped_usr_paths:
                logger.info(
                    "Skipped %d missing modified /usr path(s) under source_root: %s",
                    len(skipped_usr_paths),
                    ", ".join(skipped_usr_paths),
                )

            filter_rules = build_rsync_filters(self._config.excludes, existing_usr_paths)
            logger.info("Compiled %d rsync filter rule(s)", len(filter_rules))
            for rule in filter_rules:
                logger.debug("rsync filter: %s", rule)
            filter_text = render_rsync_filter_file(filter_rules)

            if latest_id is not None:
                latest_target = dest_root / latest_id.name
                cp_argv = [
                    "cp",
                    "-a",
                    "-T",
                    "--reflink=always",
                    "--",
                    str(latest_target),
                    str(in_progress),
                ]
                logger.debug("Cloning CoW base: %s", cp_argv)
                cp_res = self._runner.run(cp_argv)
                if cp_res.returncode != 0:
                    cp_err = cp_res.stderr.decode("utf-8", errors="replace").strip()
                    raise CommandError(
                        f"CoW clone cp --reflink=always failed (exit {cp_res.returncode}): {cp_err}"
                    )
                logger.info("Cloned CoW base from %s into %s", latest_id.name, IN_PROGRESS_DIRNAME)
            else:
                try:
                    os.mkdir(in_progress, 0o755)
                except OSError as exc:
                    raise BackupError(
                        f"Failed to create staging dir {in_progress}: {exc}"
                    ) from exc

            src_arg = f"{self._config.source_root.as_posix().rstrip('/')}/"
            dst_arg = f"{in_progress.as_posix()}/"
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=dest_root,
                    prefix=".filter-",
                    suffix=".rules",
                    delete=True,
                ) as filter_file:
                    filter_file.write(filter_text.encode("utf-8"))
                    filter_file.flush()
                    rsync_argv = [
                        "rsync",
                        "-aAXH",
                        "--numeric-ids",
                        "--one-file-system",
                        "--delete",
                        "--delete-excluded",
                        "--itemize-changes",
                        "--stats",
                        f"--filter=merge {filter_file.name}",
                        "--",
                        src_arg,
                        dst_arg,
                    ]
                    logger.debug("Running rsync: %s", rsync_argv)
                    rsync_res = self._runner.run(rsync_argv)
            except OSError as exc:
                raise BackupError(
                    f"Failed to create or manage rsync filter file in {dest_root}: {exc}"
                ) from exc

            rsync_stdout = rsync_res.stdout.decode("utf-8", errors="replace")
            rsync_stderr = rsync_res.stderr.decode("utf-8", errors="replace")
            rsync_changes_log = (
                rsync_stdout
                if not rsync_stderr
                else f"{rsync_stdout}\n[stderr]\n{rsync_stderr}"
            )

            self._log_rsync_output(
                rsync_stdout,
                rsync_stderr,
                rsync_res.returncode,
                snapshot_dir / MANIFEST_REL_DIR / "rsync-changes.log",
            )

            if rsync_res.returncode not in {0, 24}:
                raise CommandError(
                    f"rsync failed with exit code {rsync_res.returncode}: {rsync_stderr.strip()}"
                )

            apt_manual = self._probe.apt_manual()
            apt_hold = self._probe.apt_hold()
            dpkg_selections = self._probe.dpkg_selections()
            systemd_enabled = self._probe.systemd_enabled()

            elapsed_pre_write = self._monotonic_clock() - t0
            manifests = SnapshotManifests(
                snapshot_id=snapshot_id,
                run_timestamp=run_time,
                elapsed_seconds=elapsed_pre_write,
                rsync_exit_code=rsync_res.returncode,
                verify_ran=isinstance(decision, RunVerify),
                last_verify_date=effective_verify_date,
                apt_manual=apt_manual,
                apt_hold=apt_hold,
                dpkg_selections=dpkg_selections,
                systemd_enabled=systemd_enabled,
                dpkg_verify=effective_verify_output,
                rsync_changes=rsync_changes_log,
            )
            manifest_sizes = write_snapshot_manifests(
                in_progress / MANIFEST_REL_DIR, manifests
            )
            logger.info(
                "Wrote %d manifest files: %s",
                len(manifest_sizes),
                ", ".join(f"{name}={size}B" for name, size in sorted(manifest_sizes.items())),
            )

            # Atomic publish (validate .latest.tmp before renaming in_progress -> snapshot_dir)
            self._cleanup_stale_latest_tmp(dest_root)
            try:
                os.rename(in_progress, snapshot_dir)
                latest_tmp = dest_root / ".latest.tmp"
                os.symlink(snapshot_id.name, latest_tmp)
                os.replace(latest_tmp, dest_root / LATEST_SYMLINK)
                _fsync_dir_nofollow(dest_root)
            except OSError as exc:
                raise BackupError(
                    f"Atomic snapshot publish failed for {snapshot_dir}: {exc}"
                ) from exc

            logger.info("Published snapshot %s and updated 'latest' symlink", snapshot_id.name)

            if new_state is not None:
                save_verify_state(dest_root, new_state)
                logger.info(
                    "Persisted verify state (last_verify_date=%s)",
                    new_state.last_verify_date.isoformat(),
                )

            try:
                found_snapshots = self._discover_snapshots()
                prune_plan = plan_gfs_prune(
                    found_snapshots,
                    run_time,
                    self._config.timezone,
                    self._config.retention,
                    protected_id=snapshot_id,
                )
                self._log_prune_plan(prune_plan, dry_run=False)
                for expired_id in prune_plan.prune:
                    expired_path = dest_root / expired_id.name
                    safe_rmtree(expired_path)
                    logger.info("Pruned expired snapshot %s", expired_id.name)
            except Exception as exc:
                logger.error(
                    "Post-publish prune failed (snapshot %s remains published): %s",
                    snapshot_id.name,
                    exc,
                )
                if isinstance(exc, BackupError):
                    raise
                raise BackupError(f"Post-publish prune failed: {exc}") from exc

            total_elapsed = self._monotonic_clock() - t0
            logger.info(
                "Completed backup %s in %.2fs",
                snapshot_id.name,
                total_elapsed,
            )
            return BackupRunResult(
                snapshot_id=snapshot_id,
                snapshot_path=snapshot_dir,
                verify_decision=decision,
                modified_usr_files=existing_usr_paths,
                rsync_exit_code=rsync_res.returncode,
                prune_plan=prune_plan,
                elapsed_seconds=total_elapsed,
            )

    def dry_run(self, verify_mode: VerifyMode = VerifyMode.AUTO) -> DryRunReport:
        """Simulate a backup run strictly read-only without mutating disk state."""
        snapshot_id = SnapshotId.from_datetime(self._clock())
        run_time = snapshot_id.timestamp
        dest_root = self._config.dest_root

        self._log_startup(snapshot_id, run_time, verify_mode, dry_run=True)
        self._validate_source_and_overlap()

        dest_st = _lstat_optional(dest_root)
        if dest_st is not None:
            self._validate_existing_dest_root(dest_st)
            self._validate_latest_symlink()
            if _lstat_optional(dest_root / snapshot_id.name) is not None:
                raise SnapshotCollisionError(
                    f"Target snapshot already exists: {dest_root / snapshot_id.name}"
                )
            prior_state = load_verify_state(dest_root)
            existing_snapshots = self._discover_snapshots()
        else:
            prior_state = None
            existing_snapshots = []

        run_date = run_time.astimezone(self._config.timezone).date()
        decision = decide_verify(prior_state, run_date, self._config.verify_weekday, verify_mode)
        logger.info(
            "Dry-run verify decision: %s (reason=%s)",
            type(decision).__name__,
            decision.reason,
        )

        candidate_usr = prior_state.modified_usr_files if prior_state is not None else ()
        existing_usr, _ = self._filter_existing_usr_paths(candidate_usr)
        filter_rules = build_rsync_filters(self._config.excludes, existing_usr)
        for rule in filter_rules:
            logger.debug("Dry-run rsync filter: %s", rule)

        simulated_snapshots = [*existing_snapshots, snapshot_id]
        prune_plan = plan_gfs_prune(
            simulated_snapshots,
            run_time,
            self._config.timezone,
            self._config.retention,
            protected_id=snapshot_id,
        )
        self._log_prune_plan(prune_plan, dry_run=True)

        return DryRunReport(
            snapshot_id=snapshot_id,
            verify_decision=decision,
            modified_usr_files=existing_usr,
            filter_rules=filter_rules,
            prune_plan=prune_plan,
        )
