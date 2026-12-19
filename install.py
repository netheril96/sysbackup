#!/usr/bin/env python3
"""Root installer for sysbackup package, configuration, and systemd units."""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

# Prevent root-owned __pycache__ creation inside the developer's Git checkout.
sys.dont_write_bytecode = True

if TYPE_CHECKING:
    from sysbackup.domain import CommandRunner


class InstallError(Exception):
    """Fail-fast error raised during sysbackup installation."""


def _escape_systemd_token(raw: str) -> str:
    if "\x00" in raw or "\n" in raw or "\r" in raw:
        raise InstallError(f"Path contains forbidden NUL or newline characters: {raw!r}")
    escaped = raw.replace("%", "%%").replace("\\", "\\\\").replace('"', '\\"')
    if any(ch.isspace() for ch in raw) or any(ch in raw for ch in ('"', "'", "\\")):
        return f'"{escaped}"'
    return escaped


def escape_systemd_path(path: Path) -> str:
    """Escape a filesystem path for systemd unit directives."""
    return _escape_systemd_token(str(path))


def validate_on_calendar(expr: str, runner: CommandRunner) -> str:
    """Validate a systemd OnCalendar expression via `systemd-analyze calendar --`."""
    if not expr or not expr.strip() or expr != expr.strip():
        raise InstallError(f"Invalid OnCalendar expression: {expr!r}")
    if "\x00" in expr or "\n" in expr or "\r" in expr:
        raise InstallError(f"OnCalendar contains forbidden NUL or newline characters: {expr!r}")

    res = runner.run(["systemd-analyze", "calendar", "--", expr], env={"LC_ALL": "C"})
    stdout_text = res.stdout.decode("utf-8", errors="replace")
    stderr_text = res.stderr.decode("utf-8", errors="replace")
    if res.returncode != 0:
        raise InstallError(
            f"systemd-analyze rejected OnCalendar {expr!r} (exit {res.returncode}): "
            f"{stderr_text.strip() or stdout_text.strip()}"
        )
    if "Next elapse: never" in stdout_text:
        raise InstallError(f"OnCalendar expression never elapses: {expr!r}")
    return expr


def _replace_unit_line(template: str, prefix: str, replacement: str) -> str:
    lines = template.splitlines()
    replaced = 0
    out: list[str] = []
    for line in lines:
        if line.startswith(prefix):
            out.append(replacement)
            replaced += 1
        else:
            out.append(line)
    if replaced != 1:
        raise InstallError(
            f"Expected exactly 1 line starting with {prefix!r}, found {replaced}"
        )
    return "\n".join(out) + "\n"


def render_service_unit(
    template: str,
    *,
    lib_dir: Path,
    config_path: Path,
    dest_root: Path,
) -> str:
    """Render sysbackup.service with configured lib_dir, config_path, and dest_root."""
    env_assignment = _escape_systemd_token(f"PYTHONPATH={lib_dir}")
    rendered = _replace_unit_line(
        template,
        "Environment=PYTHONPATH=",
        f"Environment={env_assignment}",
    )
    rendered = _replace_unit_line(
        rendered,
        "ExecStart=",
        f"ExecStart=/usr/bin/python3 -sP -m sysbackup --config {escape_systemd_path(config_path)}",
    )
    return _replace_unit_line(
        rendered,
        "ReadWritePaths=",
        f"ReadWritePaths={escape_systemd_path(dest_root)}",
    )


def render_timer_unit(template: str, *, on_calendar: str) -> str:
    """Render sysbackup.timer with the validated OnCalendar expression."""
    return _replace_unit_line(template, "OnCalendar=", f"OnCalendar={on_calendar}")


def _ensure_dir_0755(path: Path, *, chown_root: bool) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        path.mkdir(parents=True, exist_ok=True)
    else:
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise InstallError(f"Expected real directory, found symlink or non-dir: {path}")
    os.chmod(path, 0o755)
    if chown_root:
        os.chown(path, 0, 0)


def _atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    mode: int,
    chown_root: bool,
) -> None:
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        pass
    else:
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise InstallError(f"Refusing to overwrite symlink or non-regular file: {target}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}-",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            os.fchmod(tmp_file.fileno(), mode)
            if chown_root:
                os.fchown(tmp_file.fileno(), 0, 0)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    except OSError as exc:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise InstallError(f"Failed to write {target}: {exc}") from exc


def _copy_python_sources(src_dir: Path, dst_dir: Path, *, chown_root: bool) -> None:
    os.chmod(dst_dir, 0o755)
    if chown_root:
        os.chown(dst_dir, 0, 0)

    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            continue
        if entry.name == "__pycache__" or entry.name.endswith((".pyc", ".pyo")):
            continue
        if entry.is_dir():
            sub_dst = dst_dir / entry.name
            sub_dst.mkdir(mode=0o755)
            _copy_python_sources(entry, sub_dst, chown_root=chown_root)
        elif entry.is_file() and entry.suffix == ".py":
            file_dst = dst_dir / entry.name
            shutil.copyfile(entry, file_dst)
            os.chmod(file_dst, 0o644)
            if chown_root:
                os.chown(file_dst, 0, 0)


def _harden_staged_tree(root: Path, *, chown_root: bool) -> None:
    os.chmod(root, 0o755)
    if chown_root:
        os.chown(root, 0, 0)
    for current, dirs, files in os.walk(root):
        cur = Path(current)
        for d in dirs:
            dp = cur / d
            if not dp.is_symlink():
                os.chmod(dp, 0o755)
                if chown_root:
                    os.chown(dp, 0, 0)
        for f in files:
            fp = cur / f
            if not fp.is_symlink():
                os.chmod(fp, 0o644)
                if chown_root:
                    os.chown(fp, 0, 0)


def run_install(
    *,
    repo_root: Path,
    lib_dir: Path = Path("/usr/local/lib/sysbackup"),
    etc_dir: Path = Path("/etc/sysbackup"),
    systemd_dir: Path = Path("/etc/systemd/system"),
    on_calendar: str = "*-*-* 05:17:00",
    euid: Callable[[], int] = os.geteuid,
    runner: CommandRunner | None = None,
    chown_root: bool | None = None,
) -> None:
    """Install sysbackup code, config, and systemd units as root."""
    if euid() != 0:
        raise InstallError("install.py must be run as root (euid == 0)")

    # Import sysbackup modules only after sys.dont_write_bytecode = True.
    sys_path_added = False
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        sys_path_added = True
    try:
        from sysbackup.config import load_config
        from sysbackup.snapshot import SubprocessRunner
    finally:
        if sys_path_added and sys.path and sys.path[0] == repo_str:
            sys.path.pop(0)

    effective_chown = (os.geteuid() == 0) if chown_root is None else chown_root
    effective_runner: CommandRunner = runner if runner is not None else SubprocessRunner()

    validated_calendar = validate_on_calendar(on_calendar, effective_runner)

    src_pkg = repo_root / "sysbackup"
    src_cfg = repo_root / "config.toml"
    src_service = repo_root / "systemd" / "sysbackup.service"
    src_timer = repo_root / "systemd" / "sysbackup.timer"
    if not src_pkg.is_dir():
        raise InstallError(f"Source package directory missing: {src_pkg}")
    for required_file in (src_cfg, src_service, src_timer):
        if not required_file.is_file():
            raise InstallError(f"Required source file missing: {required_file}")

    cfg_bytes = src_cfg.read_bytes()
    service_tmpl = src_service.read_text(encoding="utf-8")
    timer_tmpl = src_timer.read_text(encoding="utf-8")

    # 1. Stage .py-only package, compileall as root, and atomically swap into lib_dir/sysbackup
    _ensure_dir_0755(lib_dir, chown_root=effective_chown)
    target_pkg = lib_dir / "sysbackup"
    try:
        target_st = os.lstat(target_pkg)
    except FileNotFoundError:
        target_st = None
    if target_st is not None and (
        stat.S_ISLNK(target_st.st_mode) or not stat.S_ISDIR(target_st.st_mode)
    ):
        raise InstallError(f"Existing package target is symlink or non-dir: {target_pkg}")

    stage_dir = Path(tempfile.mkdtemp(prefix=".sysbackup-stage-", dir=lib_dir))
    try:
        _copy_python_sources(src_pkg, stage_dir, chown_root=effective_chown)
        compile_res = effective_runner.run(
            ["/usr/bin/python3", "-m", "compileall", "-q", "-d", str(target_pkg), str(stage_dir)],
            env={"LC_ALL": "C"},
        )
        if compile_res.returncode != 0:
            err = compile_res.stderr.decode("utf-8", errors="replace").strip()
            raise InstallError(
                f"Bytecode compilation failed (exit {compile_res.returncode}): {err}"
            )
        _harden_staged_tree(stage_dir, chown_root=effective_chown)

        old_pkg = lib_dir / "sysbackup.old"
        if os.path.lexists(old_pkg):
            old_st = os.lstat(old_pkg)
            if not stat.S_ISLNK(old_st.st_mode) and stat.S_ISDIR(old_st.st_mode):
                shutil.rmtree(old_pkg)
            else:
                old_pkg.unlink()

        swapped_old = False
        if target_st is not None:
            os.rename(target_pkg, old_pkg)
            swapped_old = True
        try:
            os.rename(stage_dir, target_pkg)
        except OSError as exc:
            if swapped_old and os.path.lexists(old_pkg) and not os.path.lexists(target_pkg):
                with contextlib.suppress(OSError):
                    os.rename(old_pkg, target_pkg)
            raise InstallError(
                f"Failed to swap staged package into {target_pkg}: {exc}"
            ) from exc
        if os.path.lexists(old_pkg):
            shutil.rmtree(old_pkg)
    except BaseException:
        if stage_dir.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(stage_dir)
        raise

    # 2. Install config.toml.example (always) and config.toml (only if absent)
    _ensure_dir_0755(etc_dir, chown_root=effective_chown)
    _atomic_write_bytes(
        etc_dir / "config.toml.example",
        cfg_bytes,
        mode=0o644,
        chown_root=effective_chown,
    )
    active_config_path = etc_dir / "config.toml"
    try:
        cfg_st = os.lstat(active_config_path)
    except FileNotFoundError:
        _atomic_write_bytes(
            active_config_path,
            cfg_bytes,
            mode=0o644,
            chown_root=effective_chown,
        )
    else:
        if stat.S_ISLNK(cfg_st.st_mode) or not stat.S_ISREG(cfg_st.st_mode):
            raise InstallError(
                f"Active config is symlink or non-regular file: {active_config_path}"
            )

    # 3. Single source of truth: load dest_root from active config.toml
    active_cfg = load_config(active_config_path)
    dest_root = active_cfg.dest_root
    try:
        dest_st = os.lstat(dest_root)
    except FileNotFoundError:
        if not dest_root.parent.is_dir():
            raise InstallError(
                f"dest_root parent directory does not exist: {dest_root.parent}"
            ) from None
        os.mkdir(dest_root, 0o700)
        os.chmod(dest_root, 0o700)
        if effective_chown:
            os.chown(dest_root, 0, 0)
    else:
        if stat.S_ISLNK(dest_st.st_mode) or not stat.S_ISDIR(dest_st.st_mode):
            raise InstallError(f"dest_root is symlink or non-directory: {dest_root}")
        os.chmod(dest_root, 0o700)
        if effective_chown:
            os.chown(dest_root, 0, 0)

    # 4. Install systemd service & timer units and enable timer
    _ensure_dir_0755(systemd_dir, chown_root=effective_chown)
    rendered_service = render_service_unit(
        service_tmpl,
        lib_dir=lib_dir,
        config_path=active_config_path,
        dest_root=dest_root,
    )
    rendered_timer = render_timer_unit(timer_tmpl, on_calendar=validated_calendar)
    _atomic_write_bytes(
        systemd_dir / "sysbackup.service",
        rendered_service.encode("utf-8"),
        mode=0o644,
        chown_root=effective_chown,
    )
    _atomic_write_bytes(
        systemd_dir / "sysbackup.timer",
        rendered_timer.encode("utf-8"),
        mode=0o644,
        chown_root=effective_chown,
    )

    for sysctl_argv in (
        ["systemctl", "daemon-reload"],
        ["systemctl", "enable", "--now", "sysbackup.timer"],
    ):
        res = effective_runner.run(sysctl_argv, env={"LC_ALL": "C"})
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise InstallError(
                f"Command {sysctl_argv!r} failed (exit {res.returncode}): {err}"
            )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for install.py."""
    parser = argparse.ArgumentParser(
        prog="install.py",
        description="Install sysbackup to root-owned system paths and enable systemd timer.",
    )
    parser.add_argument(
        "--on-calendar",
        default="*-*-* 05:17:00",
        help="systemd OnCalendar schedule (default: *-*-* 05:17:00)",
    )
    parser.add_argument("--lib-dir", type=Path, default=Path("/usr/local/lib/sysbackup"))
    parser.add_argument("--etc-dir", type=Path, default=Path("/etc/sysbackup"))
    parser.add_argument("--systemd-dir", type=Path, default=Path("/etc/systemd/system"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for install.py."""
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    repo_root = Path(__file__).resolve().parent
    try:
        run_install(
            repo_root=repo_root,
            lib_dir=ns.lib_dir,
            etc_dir=ns.etc_dir,
            systemd_dir=ns.systemd_dir,
            on_calendar=ns.on_calendar,
        )
    except Exception as exc:
        sys.stderr.write(f"install.py error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
