"""Fast host-side XFS CoW reflink + real rsync integration tests."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from sysbackup.domain import (
    IN_PROGRESS_DIRNAME,
    LATEST_SYMLINK,
    LOCK_FILENAME,
    MANIFEST_REL_DIR,
    BackupConfig,
    IntegrityError,
    LockBusyError,
    ReflinkUnsupportedError,
    RetentionPolicy,
    VerifyMode,
)
from sysbackup.snapshot import BackupEngine, BackupLock, SubprocessRunner

SHANGHAI = ZoneInfo("Asia/Shanghai")


class _StubProbe:
    def __init__(self, verify_output: str = "") -> None:
        self.verify_output = verify_output

    def apt_manual(self) -> str:
        return "git\n"

    def apt_hold(self) -> str:
        return ""

    def dpkg_selections(self) -> str:
        return "bash\tinstall\n"

    def systemd_enabled(self) -> str:
        return "sysbackup.timer enabled enabled\n"

    def dpkg_verify(self) -> str:
        return self.verify_output


@pytest.fixture
def xfs_dir() -> Iterator[Path]:
    """Create a unique temporary directory on an XFS/reflink-capable filesystem."""
    if shutil.which("rsync") is None or shutil.which("cp") is None:
        pytest.skip("rsync and cp are required for XFS integration tests")

    base_env = os.environ.get("SYSBACKUP_XFS_TEST_DIR")
    base_dir = Path(base_env) if base_env else (Path.home() / ".cache" / "sysbackup-it")
    base_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=base_dir, prefix="xfs-it-") as tmp:
        root = Path(tmp)
        src = root / ".probe-src"
        dst = root / ".probe-dst"
        src.write_bytes(b"reflink-probe")
        res = subprocess.run(
            ["cp", "--reflink=always", "--", str(src), str(dst)],
            capture_output=True,
            check=False,
        )
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)
        if res.returncode != 0:
            pytest.skip(f"cp --reflink=always unsupported in {base_dir}")
        yield root


def _make_config(source_root: Path, dest_root: Path, *, daily: int = 7) -> BackupConfig:
    return BackupConfig(
        source_root=source_root,
        dest_root=dest_root,
        timezone=SHANGHAI,
        retention=RetentionPolicy(daily=daily, weekly=4, monthly=6),
        verify_weekday=6,
        excludes=("/var/cache/***", "/var/tmp/***"),
    )


def _restore_writable_tree(root: Path) -> None:
    if not root.exists():
        return
    for current, dirs, _files in os.walk(root):
        cur_path = Path(current)
        if not cur_path.is_symlink():
            cur_mode = stat.S_IMODE(os.lstat(cur_path).st_mode)
            if (cur_mode & 0o700) != 0o700:
                os.chmod(cur_path, cur_mode | 0o700)
        for d in dirs:
            dp = cur_path / d
            if not dp.is_symlink():
                d_mode = stat.S_IMODE(os.lstat(dp).st_mode)
                if (d_mode & 0o700) != 0o700:
                    os.chmod(dp, d_mode | 0o700)


class TestXfsRealIntegration:
    def test_reflink_cow_spaces_readonly_dirs_delete_excluded_and_prune(
        self, xfs_dir: Path
    ) -> None:
        src = xfs_dir / "my source"
        dest = xfs_dir / "my dest"

        (src / "etc" / "ro dir" / "sub").mkdir(parents=True)
        (src / "etc" / "café config.txt").write_text("v1\n", encoding="utf-8")
        (src / "etc" / "ro dir" / "sub" / "secret.txt").write_text("ro\n", encoding="utf-8")
        (src / "usr" / "local" / "bin").mkdir(parents=True)
        payload = b"XFS_COW_DATA_" * 8192
        (src / "usr" / "local" / "bin" / "my tool").write_bytes(payload)
        (src / "usr" / "share").mkdir(parents=True)
        (src / "usr" / "share" / "stock.txt").write_text("stock\n", encoding="utf-8")
        (src / "usr" / "share" / "mod.conf").write_text("custom\n", encoding="utf-8")
        (src / "usr" / "share" / "broken-mod").symlink_to("/nonexistent/target")
        (src / "var" / "cache").mkdir(parents=True)
        (src / "var" / "cache" / "ephemeral.bin").write_text("skip\n", encoding="utf-8")

        # Make etc/ro dir/sub and etc/ro dir read-only 0555
        os.chmod(src / "etc" / "ro dir" / "sub", 0o555)
        os.chmod(src / "etc" / "ro dir", 0o555)

        try:
            verify_out = (
                "??5??????   /usr/share/mod.conf\n"
                "?M???????   /usr/share/broken-mod\n"
            )
            probe = _StubProbe(verify_output=verify_out)
            runner = SubprocessRunner()
            t = [datetime(2026, 12, 18, 5, 17, 0, tzinfo=SHANGHAI)]

            engine = BackupEngine(
                _make_config(src, dest, daily=2),
                runner,
                probe,
                clock=lambda: t[0],
            )

            # Day 1: initial snapshot
            res1 = engine.run(VerifyMode.AUTO)
            s1 = res1.snapshot_path
            assert (s1 / "etc" / "café config.txt").read_text(encoding="utf-8") == "v1\n"
            ro_secret = s1 / "etc" / "ro dir" / "sub" / "secret.txt"
            assert ro_secret.read_text(encoding="utf-8") == "ro\n"
            assert (s1 / "usr" / "local" / "bin" / "my tool").read_bytes() == payload
            assert (s1 / "usr" / "share" / "mod.conf").read_text(encoding="utf-8") == "custom\n"
            assert os.readlink(s1 / "usr" / "share" / "broken-mod") == "/nonexistent/target"
            assert not (s1 / "usr" / "share" / "stock.txt").exists()
            assert not (s1 / "var" / "cache" / "ephemeral.bin").exists()
            assert os.readlink(dest / LATEST_SYMLINK) == res1.snapshot_id.name

            # Day 2 (Dec 19, <7d and not Sunday -> non-verify run): preserves dpkg-verify.txt & CoW
            t[0] = datetime(2026, 12, 19, 5, 17, 0, tzinfo=SHANGHAI)
            res2 = engine.run(VerifyMode.AUTO)
            s2 = res2.snapshot_path
            assert (s2 / MANIFEST_REL_DIR / "dpkg-verify.txt").read_text(
                encoding="utf-8"
            ) == verify_out
            ino1 = os.stat(s1 / "usr" / "local" / "bin" / "my tool").st_ino
            ino2 = os.stat(s2 / "usr" / "local" / "bin" / "my tool").st_ino
            assert ino1 != ino2  # Independent inodes via CoW reflink!
            # Mutate s2's file and confirm s1 remains intact (true CoW copy, not hardlink)
            (s2 / "usr" / "local" / "bin" / "my tool").write_bytes(b"MUTATED")
            assert (s1 / "usr" / "local" / "bin" / "my tool").read_bytes() == payload

            # Day 3 (Dec 20): force verify with reverted /usr/share/mod.conf (no longer modified).
            # daily=2 keeps s2 & s3 and prunes s1 (containing 0555 etc/ro dir!) via safe_rmtree.
            probe.verify_output = ""
            t[0] = datetime(2026, 12, 20, 5, 17, 0, tzinfo=SHANGHAI)
            res3 = engine.run(VerifyMode.FORCE)
            s3 = res3.snapshot_path
            assert not (s3 / "usr" / "share" / "mod.conf").exists()
            assert not (s3 / "usr" / "share" / "broken-mod").exists()
            assert (s2 / "usr" / "share" / "mod.conf").exists()
            assert res3.prune_plan.prune == (res1.snapshot_id,)
            assert not s1.exists()
            assert s2.is_dir()
            assert s3.is_dir()
        finally:
            _restore_writable_tree(src)
            _restore_writable_tree(dest)

    def test_stale_in_progress_readonly_and_latest_tmp_recovery(self, xfs_dir: Path) -> None:
        src = xfs_dir / "src"
        dest = xfs_dir / "dest"
        src.mkdir()
        (src / "etc").mkdir()
        (src / "etc" / "hostname").write_text("debian\n", encoding="utf-8")
        dest.mkdir(mode=0o700)

        stale_ro = dest / IN_PROGRESS_DIRNAME / "ro"
        stale_ro.mkdir(parents=True)
        (stale_ro / "leftover").write_text("stale", encoding="utf-8")
        os.chmod(stale_ro, 0o555)
        (dest / ".latest.tmp").symlink_to("2020-01-01_000000Z")

        engine = BackupEngine(
            _make_config(src, dest),
            SubprocessRunner(),
            _StubProbe(),
            clock=lambda: datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC),
        )
        res = engine.run()
        assert not (dest / IN_PROGRESS_DIRNAME).exists()
        assert not (dest / ".latest.tmp").exists()
        assert os.readlink(dest / LATEST_SYMLINK) == res.snapshot_id.name
        assert (res.snapshot_path / "etc" / "hostname").read_text(encoding="utf-8") == "debian\n"

    def test_fail_closed_tampering_permissions_non_reflink_and_lock(
        self, xfs_dir: Path, tmp_path: Path
    ) -> None:
        src = xfs_dir / "src"
        src.mkdir()
        runner = SubprocessRunner()
        probe = _StubProbe()
        ts = datetime(2026, 12, 19, 5, 17, 0, tzinfo=UTC)

        # 1. .in-progress as symlink -> IntegrityError (target untouched)
        dest1 = xfs_dir / "dest1"
        dest1.mkdir(mode=0o700)
        victim_dir = xfs_dir / "victim_dir"
        victim_dir.mkdir()
        (victim_dir / "keep.txt").write_text("precious", encoding="utf-8")
        (dest1 / IN_PROGRESS_DIRNAME).symlink_to(victim_dir)
        with pytest.raises(IntegrityError, match=r"\.in-progress"):
            BackupEngine(_make_config(src, dest1), runner, probe, clock=lambda: ts).run()
        assert (victim_dir / "keep.txt").read_text(encoding="utf-8") == "precious"

        # 2. SnapshotId-named symlink in dest_root -> IntegrityError during discovery
        dest2 = xfs_dir / "dest2"
        dest2.mkdir(mode=0o700)
        (dest2 / "2020-01-01_000000Z").symlink_to(victim_dir)
        with pytest.raises(IntegrityError, match="not a real directory"):
            BackupEngine(
                _make_config(src, dest2), runner, probe, clock=lambda: ts
            ).dry_run()
        assert (victim_dir / "keep.txt").read_text(encoding="utf-8") == "precious"

        # 3. Permissive 0755 dest_root -> IntegrityError
        dest3 = xfs_dir / "dest3"
        dest3.mkdir(mode=0o755)
        os.chmod(dest3, 0o755)
        with pytest.raises(IntegrityError, match="0700"):
            BackupEngine(_make_config(src, dest3), runner, probe, clock=lambda: ts).run()

        # 4. Non-reflink /tmp (tmpfs) -> ReflinkUnsupportedError
        dest_tmpfs = tmp_path / "dest_tmpfs"
        probe_src = tmp_path / "probe_check_src"
        probe_dst = tmp_path / "probe_check_dst"
        probe_src.write_bytes(b"x")
        cp_check = subprocess.run(
            ["cp", "--reflink=always", "--", str(probe_src), str(probe_dst)],
            capture_output=True,
            check=False,
        )
        if cp_check.returncode != 0:
            with pytest.raises(ReflinkUnsupportedError, match="reflink"):
                BackupEngine(
                    _make_config(src, dest_tmpfs), runner, probe, clock=lambda: ts
                ).run()

        # 5. Concurrent BackupLock -> LockBusyError
        dest4 = xfs_dir / "dest4"
        dest4.mkdir(mode=0o700)
        with (
            BackupLock(dest4 / LOCK_FILENAME),
            pytest.raises(LockBusyError, match="holds lock"),
        ):
            BackupEngine(_make_config(src, dest4), runner, probe, clock=lambda: ts).run()
        assert (dest4 / LOCK_FILENAME).exists()  # Never unlinked
