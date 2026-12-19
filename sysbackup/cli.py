"""Command-line interface entrypoint for sysbackup."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from sysbackup.config import load_config
from sysbackup.domain import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_LOCK_BUSY,
    EXIT_OK,
    BackupError,
    CommandRunner,
    ConfigError,
    LockBusyError,
    VerifyMode,
)
from sysbackup.manifests import SubprocessSystemProbe, SystemProbe
from sysbackup.snapshot import BackupEngine, DryRunReport, SubprocessRunner

logger = logging.getLogger("sysbackup.cli")

_LOG_LEVELS: dict[str, int] = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
}


def parse_now_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 date+time string with explicit timezone into whole-second UTC."""
    if not raw or raw != raw.strip():
        raise ConfigError(f"--now must be a non-empty ISO-8601 timestamp without padding: {raw!r}")
    if "T" not in raw.upper() and " " not in raw:
        raise ConfigError(
            f"--now must include both date and time with explicit timezone: {raw!r}"
        )
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid --now ISO-8601 timestamp {raw!r}: {exc}") from exc

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ConfigError(f"--now timestamp must include an explicit timezone offset or Z: {raw!r}")

    try:
        return dt.astimezone(UTC).replace(microsecond=0)
    except OverflowError as exc:
        raise ConfigError(f"--now timestamp out of UTC range {raw!r}: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse CLI parser for sysbackup."""
    parser = argparse.ArgumentParser(
        prog="sysbackup",
        description="Generic Debian root backup using XFS CoW reflinks and GFS retention.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to TOML configuration file (e.g. /etc/sysbackup/config.toml)",
    )
    parser.add_argument(
        "--verify",
        choices=("auto", "force", "skip"),
        default="auto",
        help="Weekly dpkg --verify mode (default: auto)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate backup without acquiring lock or writing to dest_root",
    )
    parser.add_argument(
        "--now",
        default=None,
        help="Override current wall clock with ISO-8601 timestamp (must include timezone)",
    )
    parser.add_argument(
        "--log-level",
        choices=("debug", "info", "warning"),
        default="info",
        help="Stderr logging verbosity (default: info)",
    )
    return parser


def configure_logging(level_name: str, *, stream: TextIO | None = None) -> None:
    """Configure structured timestamped logging on the sysbackup package logger."""
    level = _LOG_LEVELS.get(level_name)
    if level is None:
        raise ConfigError(f"Unsupported --log-level: {level_name!r}")

    target_stream = sys.stderr if stream is None else stream
    pkg_logger = logging.getLogger("sysbackup")
    pkg_logger.setLevel(level)
    for existing in list(pkg_logger.handlers):
        pkg_logger.removeHandler(existing)
        existing.close()

    handler = logging.StreamHandler(target_stream)
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    pkg_logger.addHandler(handler)


def format_dry_run_report(report: DryRunReport) -> str:
    """Render a DryRunReport as a clear, human-readable inspection summary."""
    decision_name = type(report.verify_decision).__name__
    lines: list[str] = [
        f"Snapshot ID: {report.snapshot_id.name}",
        f"Verify Decision: {decision_name} ({report.verify_decision.reason})",
        f"Modified /usr files ({len(report.modified_usr_files)}):",
    ]
    if report.modified_usr_files:
        lines.extend(f"  {path}" for path in report.modified_usr_files)
    else:
        lines.append("  (none)")

    lines.append(f"Rsync Filter Rules ({len(report.filter_rules)}):")
    lines.extend(f"  {rule}" for rule in report.filter_rules)

    lines.append("Simulated Retention Plan:")
    lines.append(
        f"  Keep ({len(report.prune_plan.keep)}): "
        + (", ".join(s.name for s in report.prune_plan.keep) or "(none)")
    )
    lines.append(
        f"  Prune ({len(report.prune_plan.prune)}): "
        + (", ".join(s.name for s in report.prune_plan.prune) or "(none)")
    )
    lines.append(
        f"  Future Protected ({len(report.prune_plan.future_protected)}): "
        + (", ".join(s.name for s in report.prune_plan.future_protected) or "(none)")
    )
    return "\n".join(lines) + "\n"


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner | None = None,
    probe: SystemProbe | None = None,
) -> int:
    """CLI main entrypoint returning a process exit code."""
    parser = build_parser()
    try:
        ns = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_CONFIG

    log_level_raw = getattr(ns, "log_level", "info")
    configure_logging(str(log_level_raw))

    try:
        config_path = getattr(ns, "config", None)
        if not isinstance(config_path, Path):
            raise ConfigError(f"Invalid --config path: {config_path!r}")

        verify_raw = getattr(ns, "verify", "auto")
        verify_mode = VerifyMode(str(verify_raw))
        is_dry_run = bool(getattr(ns, "dry_run", False))
        now_raw = getattr(ns, "now", None)

        now_override: datetime | None = None
        if now_raw is not None:
            if not isinstance(now_raw, str):
                raise ConfigError(f"Invalid --now value: {now_raw!r}")
            now_override = parse_now_timestamp(now_raw)
            logger.warning("Wall clock overridden via --now: %s", now_override.isoformat())

        config = load_config(config_path)

        effective_runner: CommandRunner = runner if runner is not None else SubprocessRunner()
        effective_probe: SystemProbe = (
            probe if probe is not None else SubprocessSystemProbe(effective_runner)
        )

        if now_override is not None:
            fixed_now = now_override
            engine = BackupEngine(
                config,
                runner=effective_runner,
                probe=effective_probe,
                clock=lambda: fixed_now,
            )
        else:
            engine = BackupEngine(
                config,
                runner=effective_runner,
                probe=effective_probe,
            )

        if is_dry_run:
            report = engine.dry_run(verify_mode)
            sys.stdout.write(format_dry_run_report(report))
            sys.stdout.flush()
        else:
            engine.run(verify_mode)
    except ConfigError as exc:
        logger.error("Configuration error: %s", exc)
        return EXIT_CONFIG
    except LockBusyError as exc:
        logger.error("Lock busy: %s", exc)
        return EXIT_LOCK_BUSY
    except BackupError as exc:
        logger.error("Backup failed: %s", exc)
        return EXIT_ERROR
    except Exception:
        logger.exception("Unexpected internal error")
        return EXIT_ERROR

    return EXIT_OK
