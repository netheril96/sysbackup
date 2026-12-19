"""Rootless Podman Debian 13 + XFS end-to-end integration tests."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTAINERFILE = REPO_ROOT / "tests" / "Containerfile"

pytestmark = pytest.mark.podman


def _xfs_base_dir() -> Path:
    base_env = os.environ.get("SYSBACKUP_XFS_TEST_DIR")
    base_dir = Path(base_env) if base_env else (Path.home() / ".cache" / "sysbackup-it")
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def _probe_xfs_reflink(base_dir: Path) -> bool:
    if shutil.which("cp") is None:
        return False
    with tempfile.TemporaryDirectory(dir=base_dir, prefix="podman-probe-") as tmp:
        src = Path(tmp) / "src"
        dst = Path(tmp) / "dst"
        src.write_bytes(b"probe")
        res = subprocess.run(
            ["cp", "--reflink=always", "--", str(src), str(dst)],
            capture_output=True,
            check=False,
        )
        return res.returncode == 0


@contextmanager
def _xfs_host_dir(prefix: str = "podman-xfs-") -> Generator[Path]:
    base_dir = _xfs_base_dir()
    path = Path(tempfile.mkdtemp(dir=base_dir, prefix=prefix))
    try:
        yield path
    finally:
        # Clean subordinate-UID and read-only files via root inside the user namespace.
        cleanup = subprocess.run(
            [
                "podman",
                "unshare",
                "sh",
                "-c",
                'chmod -R u+rwx "$1" 2>/dev/null || true; rm -rf -- "$1"',
                "_",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if cleanup.returncode != 0 and path.exists():
            shutil.rmtree(path, ignore_errors=True)


@contextmanager
def _running_container(
    image: str,
    *,
    mounts: Sequence[str] = (),
    tmpfs_mounts: Sequence[str] = (),
    extra_args: Sequence[str] = (),
    command: Sequence[str] = ("sleep", "infinity"),
) -> Generator[str]:
    name = f"sysbackup-it-{uuid.uuid4().hex[:10]}"
    argv = ["podman", "run", "-d", "--name", name]
    if "--systemd=always" not in extra_args:
        argv.append("--init")
    for m in mounts:
        argv.extend(["-v", m])
    for t in tmpfs_mounts:
        argv.extend(["--tmpfs", t])
    argv.extend(extra_args)
    argv.append(image)
    argv.extend(command)

    start = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
    if start.returncode != 0:
        raise RuntimeError(f"podman run failed: {start.stderr or start.stdout}")
    cid = start.stdout.strip()
    try:
        yield cid
    finally:
        for attempt in range(2):
            with suppress(subprocess.TimeoutExpired):
                subprocess.run(
                    ["podman", "kill", cid],
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
            try:
                subprocess.run(
                    ["podman", "rm", "-f", "-t", "0", cid],
                    capture_output=True,
                    timeout=120,
                    check=False,
                )
                break
            except subprocess.TimeoutExpired:
                if attempt == 1:
                    raise


def _exec(
    cid: str,
    command: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    argv = ["podman", "exec"]
    if env:
        for key, val in env.items():
            argv.extend(["-e", f"{key}={val}"])
    argv.append(cid)
    argv.extend(command)
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)


def _exec_sh(
    cid: str,
    script: str,
    *,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    return _exec(cid, ["sh", "-euc", script], env=env, timeout=timeout)


@pytest.fixture(scope="session")
def podman_image() -> str:
    if shutil.which("podman") is None:
        pytest.skip("podman is not installed")
    base_dir = _xfs_base_dir()
    if not _probe_xfs_reflink(base_dir):
        pytest.skip(f"XFS reflink unsupported under {base_dir}")

    digest = hashlib.sha256(CONTAINERFILE.read_bytes()).hexdigest()[:12]
    tag = f"localhost/sysbackup-test:{digest}"

    exists = subprocess.run(
        ["podman", "image", "exists", tag],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if exists.returncode != 0:
        build = subprocess.run(
            ["podman", "build", "-t", tag, "-f", str(CONTAINERFILE), str(CONTAINERFILE.parent)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert build.returncode == 0, f"podman build failed:\n{build.stdout}\n{build.stderr}"
    return tag


def _write_container_config(
    cid: str,
    *,
    dest_root: str = "/dest/debian-root",
    daily: int = 7,
    weekly: int = 4,
    monthly: int = 6,
    config_path: str = "/etc/sysbackup-test.toml",
) -> None:
    script = f"""cat > {config_path} <<'EOF'
[paths]
source_root = "/"
dest_root = "{dest_root}"

[retention]
daily = {daily}
weekly = {weekly}
monthly = {monthly}
timezone = "Asia/Shanghai"

[verify]
weekday = 6

[rsync]
excludes = [
    "/var/cache/***",
    "/var/log/***",
    "/var/tmp/***",
    "/var/lib/apt/***",
    "/var/lib/dpkg/***",
    "/var/lib/swcatalog/***",
    "/var/lib/containers/***",
    "/var/lib/systemd/coredump/***",
    "/lost+found",
    "**/__pycache__/***",
]
EOF"""
    res = _exec_sh(cid, script)
    assert res.returncode == 0, res.stderr


def _run_sysbackup(
    cid: str,
    *,
    now_iso: str,
    verify: str = "auto",
    config_path: str = "/etc/sysbackup-test.toml",
    extra_env: dict[str, str] | None = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    env = {"PYTHONPATH": "/opt/repo"}
    if extra_env:
        env.update(extra_env)
    return _exec(
        cid,
        [
            "/usr/bin/python3",
            "-sP",
            "-m",
            "sysbackup",
            "--config",
            config_path,
            "--verify",
            verify,
            "--now",
            now_iso,
        ],
        env=env,
        timeout=timeout,
    )


class TestPodmanDebian13XfsE2E:
    def test_mountpoint_boundaries_and_linux_metadata_special_files(
        self, podman_image: str
    ) -> None:
        with (
            _xfs_host_dir() as xfs_dir,
            _running_container(
                podman_image,
                mounts=[f"{REPO_ROOT}:/opt/repo:ro", f"{xfs_dir}:/dest"],
                tmpfs_mounts=["/boot/efi", "/ext-sim"],
            ) as cid,
        ):
            _write_container_config(cid)

            setup = _exec_sh(
                cid,
                """
                # Separate mountpoints with sentinel files (must be skipped via --one-file-system)
                echo "efi-sentinel" > /boot/efi/EFI_SENTINEL.txt
                echo "ext-sentinel" > /ext-sim/EXT_SENTINEL.txt

                # Custom dirs, ACLs, xattrs, special bits, hard links, FIFO, dangling symlink,
                # active 0700 git repo at /etc/.git, 0555 read-only dir, multi-UID 0600 files
                mkdir -p /var/lib/newsvc /usr/local/share/links /etc/ro-custom /opt/special
                echo "acl-xattr-data" > /var/lib/newsvc/data.txt
                setfattr -n user.sysbackup -v "xattr-ok" /var/lib/newsvc/data.txt
                setfacl -m u:_apt:r-- /var/lib/newsvc/data.txt
                mkfifo /var/lib/newsvc/events.fifo

                ln -s /nonexistent/target /etc/dangling-custom.link

                echo "hardlink-payload" > /usr/local/share/links/primary.bin
                ln /usr/local/share/links/primary.bin /usr/local/share/links/secondary.bin

                echo "setuid-bin" > /usr/local/bin/suid-helper
                chmod 4755 /usr/local/bin/suid-helper
                mkdir -p /opt/special/sgid /opt/special/sticky
                chmod 2755 /opt/special/sgid
                chmod 1777 /opt/special/sticky

                # 0555 read-only directory with file inside
                echo "ro-file" > /etc/ro-custom/item.conf
                chmod 0555 /etc/ro-custom

                # Multi-UID 0600 files
                echo "root-secret" > /etc/secret-root.key
                chmod 0600 /etc/secret-root.key
                echo "apt-secret" > /var/lib/newsvc/apt-owned.key
                chown _apt:root /var/lib/newsvc/apt-owned.key
                chmod 0600 /var/lib/newsvc/apt-owned.key
                echo "uid100-secret" > /var/lib/newsvc/uid100.key
                chown 100:100 /var/lib/newsvc/uid100.key
                chmod 0600 /var/lib/newsvc/uid100.key

                # Active 0700 git repo at /etc/.git
                git -C /etc init -q
                git -C /etc config user.name "Sysbackup Test"
                git -C /etc config user.email "test@example.com"
                chmod 0700 /etc/.git
                echo "custom=1" > /etc/my-app.conf
                git -C /etc add my-app.conf
                git -C /etc commit -q -m "initial etc"

                # Probe setcap in rootless container userns (test round-trip if supported)
                echo "cap-bin" > /usr/local/bin/cap-helper
                if setcap cap_net_bind_service+ep /usr/local/bin/cap-helper 2>/dev/null; then
                    echo "supported" > /tmp/cap_supported
                else
                    echo "unsupported" > /tmp/cap_supported
                fi
                """,
            )
            assert setup.returncode == 0, setup.stderr

            res = _run_sysbackup(cid, now_iso="2026-12-21T05:17:00+08:00", verify="skip")
            assert res.returncode == 0, res.stderr

            verify = _exec_sh(
                cid,
                """
                SNAP=/dest/debian-root/latest
                # 1. Mountpoint boundaries: sentinel files must NOT exist inside snapshot
                test ! -e "$SNAP/boot/efi/EFI_SENTINEL.txt"
                test ! -e "$SNAP/ext-sim/EXT_SENTINEL.txt"

                # 2. xattrs, ACLs, FIFO, dangling symlink, hard links, special bits, UIDs, git repo
                xval=$(getfattr -n user.sysbackup --only-values "$SNAP/var/lib/newsvc/data.txt")
                test "$xval" = "xattr-ok"
                getfacl -p "$SNAP/var/lib/newsvc/data.txt" | grep -q "user:_apt:r--"
                test -p "$SNAP/var/lib/newsvc/events.fifo"
                test "$(readlink "$SNAP/etc/dangling-custom.link")" = "/nonexistent/target"

                ino_a=$(stat -c '%i' "$SNAP/usr/local/share/links/primary.bin")
                ino_b=$(stat -c '%i' "$SNAP/usr/local/share/links/secondary.bin")
                test "$ino_a" = "$ino_b"

                test "$(stat -c '%a' "$SNAP/usr/local/bin/suid-helper")" = "4755"
                test "$(stat -c '%a' "$SNAP/opt/special/sgid")" = "2755"
                test "$(stat -c '%a' "$SNAP/opt/special/sticky")" = "1777"
                test "$(stat -c '%a' "$SNAP/etc/ro-custom")" = "555"
                test "$(cat "$SNAP/etc/ro-custom/item.conf")" = "ro-file"

                test "$(stat -c '%u:%g:%a' "$SNAP/etc/secret-root.key")" = "0:0:600"
                apt_uid=$(id -u _apt)
                apt_stat=$(stat -c '%u:%g:%a' "$SNAP/var/lib/newsvc/apt-owned.key")
                test "$apt_stat" = "${apt_uid}:0:600"
                test "$(stat -c '%u:%g:%a' "$SNAP/var/lib/newsvc/uid100.key")" = "100:100:600"

                test "$(stat -c '%a' "$SNAP/etc/.git")" = "700"
                git --git-dir="$SNAP/etc/.git" log -1 --pretty=%s | grep -q "initial etc"

                if [ "$(cat /tmp/cap_supported)" = "supported" ]; then
                    getcap "$SNAP/usr/local/bin/cap-helper" | grep -q "cap_net_bind_service"
                fi
                """,
            )
            assert verify.returncode == 0, verify.stderr

    def test_real_dpkg_verify_multi_snapshot_and_gfs_pruning_lifecycle(
        self, podman_image: str
    ) -> None:
        with (
            _xfs_host_dir() as xfs_dir,
            _running_container(
                podman_image,
                mounts=[f"{REPO_ROOT}:/opt/repo:ro", f"{xfs_dir}:/dest"],
            ) as cid,
        ):
            _write_container_config(cid, daily=2, weekly=2, monthly=2)

            # Discover two real non-stripped .deb-owned regular files under /usr/share/,
            # an unmodified stock /usr/share file, and a real .deb conffile in /etc/.
            prep = _exec_sh(
                cid,
                """
                # Find 3 distinct non-symlink regular files under /usr/share owned by dpkg
                set -- $(
                    dpkg-query -S '/usr/share/*' 2>/dev/null \
                    | cut -d: -f2- | tr ',' '\n' | awk '{print $1}' \
                    | while read -r p; do
                        if [ -f "$p" ] && [ ! -L "$p" ]; then
                            echo "$p"
                        fi
                    done | head -n 3
                )
                test $# -eq 3
                echo "$1" > /tmp/mod_file
                cp "$1" /tmp/mod_file.orig
                echo "$2" > /tmp/link_file
                echo "$3" > /tmp/stock_file

                # Find a deletable .deb conffile under /etc/ (excluding podman bind mounts)
                conffile=$(
                    grep -h '^/etc/' /var/lib/dpkg/info/*.conffiles 2>/dev/null \
                    | while read -r c; do
                        case "$c" in
                            /etc/hosts|/etc/hostname|/etc/resolv.conf) continue ;;
                            /etc/passwd|/etc/group|/etc/shadow) continue ;;
                        esac
                        if [ -f "$c" ] && [ ! -L "$c" ]; then
                            echo "$c"
                            break
                        fi
                    done
                )
                test -n "$conffile"
                echo "$conffile" > /tmp/deleted_conffile
                rm -f "$conffile"

                # Day 1 mutations: custom dirs + modify/replace /usr files
                mkdir -p /etc/systemd/system /usr/local/bin /var/lib/newsvc
                mkdir -p /opt/newapp /etc/ro-prune
                echo "[Unit]" > /etc/systemd/system/custom-app.service
                echo "local-tool-v1" > /usr/local/bin/my-local-tool
                echo "svc-v1" > /var/lib/newsvc/state.db
                echo "opt-v1" > /opt/newapp/app.cfg
                echo "ro-prune-data" > /etc/ro-prune/f.txt
                chown 100:100 /etc/ro-prune/f.txt
                chmod 0555 /etc/ro-prune

                printf '\n# custom-modified-by-admin\n' >> "$1"
                rm -f "$2"
                ln -s /usr/local/bin/my-local-tool "$2"

                git -C /etc init -q
                git -C /etc config user.name "Sysbackup Test"
                git -C /etc config user.email "test@example.com"
                git -C /etc add systemd/system/custom-app.service
                git -C /etc commit -q -m "day1"
                """,
            )
            assert prep.returncode == 0, prep.stderr

            # Day 1 (Monday 2026-12-21): initial verify runs
            r1 = _run_sysbackup(cid, now_iso="2026-12-21T05:17:00+08:00")
            assert r1.returncode == 0, r1.stderr

            c1 = _exec_sh(
                cid,
                """
                SNAP=/dest/debian-root/2026-12-20_211700Z
                test -d "$SNAP"
                mod=$(cat /tmp/mod_file)
                lnk=$(cat /tmp/link_file)
                stk=$(cat /tmp/stock_file)

                # Stock /usr excluded; modified /usr + custom dirs included
                test ! -e "$SNAP${stk}"
                test -f "$SNAP${mod}"
                grep -q "custom-modified-by-admin" "$SNAP${mod}"
                test -L "$SNAP${lnk}"
                test -f "$SNAP/etc/systemd/system/custom-app.service"
                test -f "$SNAP/usr/local/bin/my-local-tool"
                test -f "$SNAP/var/lib/newsvc/state.db"
                test -f "$SNAP/opt/newapp/app.cfg"

                # Manifests populated, missing lines present from slim excludes/conffile
                STATE="$SNAP/var/backups/system-state"
                test -s "$STATE/apt-manual.txt"
                test -s "$STATE/dpkg-selections.txt"
                test -s "$STATE/systemd-enabled.txt"
                test -s "$STATE/rsync-changes.log"
                grep -q "^missing " "$STATE/dpkg-verify.txt"
                grep -q "$mod" "$STATE/dpkg-verify.txt"
                """,
            )
            assert c1.returncode == 0, c1.stderr

            # Check Day 1 manifest-meta.json
            meta1 = json.loads(
                (
                    xfs_dir
                    / "debian-root"
                    / "2026-12-20_211700Z"
                    / "var"
                    / "backups"
                    / "system-state"
                    / "manifest-meta.json"
                ).read_text(encoding="utf-8")
            )
            assert meta1["verify_ran"] is True
            assert meta1["last_verify_date"] == "2026-12-21"

            # Day 2 (Tuesday 2026-12-22): non-verify day
            m2 = _exec_sh(
                cid,
                """
                echo "svc-v2" > /var/lib/newsvc/state.db
                echo "# day2" >> /etc/systemd/system/custom-app.service
                git -C /etc add systemd/system/custom-app.service
                git -C /etc commit -q -m "day2"
                """,
            )
            assert m2.returncode == 0, m2.stderr

            r2 = _run_sysbackup(cid, now_iso="2026-12-22T05:17:00+08:00")
            assert r2.returncode == 0, r2.stderr

            c2 = _exec_sh(
                cid,
                """
                S1=/dest/debian-root/2026-12-20_211700Z
                S2=/dest/debian-root/2026-12-21_211700Z
                mod=$(cat /tmp/mod_file)
                test -f "$S2${mod}"
                test -s "$S2/var/backups/system-state/dpkg-verify.txt"
                test "$(cat "$S1/var/lib/newsvc/state.db")" = "svc-v1"
                test "$(cat "$S2/var/lib/newsvc/state.db")" = "svc-v2"
                # Distinct inodes via real XFS CoW reflinks
                ino1=$(stat -c '%i' "$S1/usr/local/bin/my-local-tool")
                ino2=$(stat -c '%i' "$S2/usr/local/bin/my-local-tool")
                test "$ino1" != "$ino2"
                """,
            )
            assert c2.returncode == 0, c2.stderr
            meta2 = json.loads(
                (
                    xfs_dir
                    / "debian-root"
                    / "2026-12-21_211700Z"
                    / "var"
                    / "backups"
                    / "system-state"
                    / "manifest-meta.json"
                ).read_text(encoding="utf-8")
            )
            assert meta2["verify_ran"] is False
            assert meta2["last_verify_date"] == "2026-12-21"

            # Day 8 (Monday 2026-12-28): revert modified /usr file and remove /opt/newapp/
            m8 = _exec_sh(
                cid,
                """
                mod=$(cat /tmp/mod_file)
                cp /tmp/mod_file.orig "$mod"
                rm -rf /opt/newapp
                """,
            )
            assert m8.returncode == 0, m8.stderr

            r8 = _run_sysbackup(cid, now_iso="2026-12-28T05:17:00+08:00")
            assert r8.returncode == 0, r8.stderr

            c8 = _exec_sh(
                cid,
                """
                S1=/dest/debian-root/2026-12-20_211700Z
                S2=/dest/debian-root/2026-12-21_211700Z
                S8=/dest/debian-root/2026-12-27_211700Z
                mod=$(cat /tmp/mod_file)
                # --delete-excluded removes reverted /usr file and deleted /opt/newapp from S8
                test ! -e "$S8${mod}"
                test ! -e "$S8/opt/newapp"
                # S2 retains them; note S1 was pruned (daily=2, same ISO week 2026-W52 as S2!)
                test -f "$S2${mod}"
                test -f "$S2/opt/newapp/app.cfg"
                test ! -e "$S1"
                """,
            )
            assert c8.returncode == 0, c8.stderr
            meta8 = json.loads(
                (
                    xfs_dir
                    / "debian-root"
                    / "2026-12-27_211700Z"
                    / "var"
                    / "backups"
                    / "system-state"
                    / "manifest-meta.json"
                ).read_text(encoding="utf-8")
            )
            assert meta8["verify_ran"] is True
            assert meta8["last_verify_date"] == "2026-12-28"

            # Long-horizon GFS pruning across weeks/months + backward clock jump
            # (verify="skip" avoids repeating 40s dpkg --verify scans on each GFS step)
            for ts_iso in (
                "2027-01-05T05:17:00+08:00",  # Jan W01
                "2027-01-12T05:17:00+08:00",  # Jan W02
                "2027-02-02T05:17:00+08:00",  # Feb W05
                "2027-02-10T05:17:00+08:00",  # Feb W06
                "2027-02-11T05:17:00+08:00",  # Feb W06 (daily 2)
            ):
                step_res = _run_sysbackup(cid, now_iso=ts_iso, verify="skip")
                assert step_res.returncode == 0, step_res.stderr

            # Backward clock jump: 2027-02-10 & 2027-02-11 become future_protected
            skew_res = _run_sysbackup(cid, now_iso="2027-02-05T05:17:00+08:00", verify="skip")
            assert skew_res.returncode == 0, skew_res.stderr

            root_entries = sorted(
                p.name
                for p in (xfs_dir / "debian-root").iterdir()
                if p.name not in {".lock", ".state", "latest"}
            )
            # Future snapshots 2027-02-09_211700Z and 2027-02-10_211700Z MUST survive,
            # plus Dec 2026 & Jan 2027 should be pruned to monthly=2 (Jan 2027 + Feb 2027)!
            assert "2027-02-09_211700Z" in root_entries
            assert "2027-02-10_211700Z" in root_entries
            assert "2027-02-04_211700Z" in root_entries
            assert "2026-12-21_211700Z" not in root_entries
            assert "2026-12-27_211700Z" not in root_entries

    def test_crash_recovery_rsync_exit_codes_and_fail_closed_security(
        self, podman_image: str
    ) -> None:
        with (
            _xfs_host_dir() as xfs_dir,
            _running_container(
                podman_image,
                mounts=[f"{REPO_ROOT}:/opt/repo:ro", f"{xfs_dir}:/dest"],
                tmpfs_mounts=["/non-reflink"],
            ) as cid,
        ):
            _write_container_config(cid)

            # 1. Baseline run on Day 1
            r1 = _run_sysbackup(cid, now_iso="2026-12-21T05:17:00+08:00", verify="skip")
            assert r1.returncode == 0, r1.stderr

            # 2. Stale .in-progress (with 0555 dir) + stale .latest.tmp recovery
            stale = _exec_sh(
                cid,
                """
                mkdir -p /dest/debian-root/.in-progress/ro
                echo "stale" > /dest/debian-root/.in-progress/ro/old
                chmod 0555 /dest/debian-root/.in-progress/ro
                ln -s 2020-01-01_000000Z /dest/debian-root/.latest.tmp
                """,
            )
            assert stale.returncode == 0, stale.stderr
            r2 = _run_sysbackup(cid, now_iso="2026-12-22T05:17:00+08:00", verify="skip")
            assert r2.returncode == 0, r2.stderr

            # 3. Deterministic rsync exit 24 (warning, publishes) vs exit 23 (fails closed)
            wrap = _exec_sh(
                cid,
                """
                mkdir -p /tmp/fakebin
                cat > /tmp/fakebin/rsync <<'EOF'
#!/bin/sh
/usr/bin/rsync "$@"
rc=$?
if [ "$rc" -ne 0 ]; then
    exit "$rc"
fi
exit "${FAKE_RSYNC_RC:-0}"
EOF
                chmod 0755 /tmp/fakebin/rsync
                """,
            )
            assert wrap.returncode == 0, wrap.stderr

            fake_path = (
                "/tmp/fakebin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin"
            )
            r24 = _run_sysbackup(
                cid,
                now_iso="2026-12-23T05:17:00+08:00",
                verify="skip",
                extra_env={
                    "PATH": fake_path,
                    "FAKE_RSYNC_RC": "24",
                },
            )
            assert r24.returncode == 0, r24.stderr
            meta24 = json.loads(
                (
                    xfs_dir
                    / "debian-root"
                    / "2026-12-22_211700Z"
                    / "var"
                    / "backups"
                    / "system-state"
                    / "manifest-meta.json"
                ).read_text(encoding="utf-8")
            )
            assert meta24["rsync_exit_code"] == 24

            r23 = _run_sysbackup(
                cid,
                now_iso="2026-12-24T05:17:00+08:00",
                verify="skip",
                extra_env={
                    "PATH": fake_path,
                    "FAKE_RSYNC_RC": "23",
                },
            )
            assert r23.returncode == 1
            assert not (xfs_dir / "debian-root" / "2026-12-23_211700Z").exists()
            assert os.readlink(xfs_dir / "debian-root" / "latest") == "2026-12-22_211700Z"

            # 4. Held .lock -> exit 75
            lock_res = _exec_sh(
                cid,
                """
                python3 -c '
import fcntl, os, subprocess, sys
fd = os.open("/dest/debian-root/.lock", os.O_RDWR | os.O_CREAT, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
res = subprocess.run(
    ["/usr/bin/python3", "-sP", "-m", "sysbackup",
     "--config", "/etc/sysbackup-test.toml", "--now", "2026-12-25T05:17:00+08:00"],
    env={"PATH": os.environ["PATH"], "PYTHONPATH": "/opt/repo"},
    capture_output=True, text=True, check=False,
)
sys.exit(res.returncode)
'
                """,
            )
            assert lock_res.returncode == 75

            # 5. Non-reflink tmpfs -> ReflinkUnsupportedError (exit 1)
            _write_container_config(
                cid, dest_root="/non-reflink/debian-root", config_path="/etc/nonreflink.toml"
            )
            non_reflink = _run_sysbackup(
                cid,
                now_iso="2026-12-25T05:17:00+08:00",
                verify="skip",
                config_path="/etc/nonreflink.toml",
            )
            assert non_reflink.returncode == 1
            assert "reflink" in non_reflink.stderr.lower()

            # 6. Tampered permissions/ownership/symlinks/state fail closed (exit 1)
            # 6a. Corrupt state
            corrupt_setup = _exec_sh(
                cid,
                """
                mkdir -p -m 0700 /dest/debian-root/.state
                cat > /tmp/orig_state.json <<'EOF'
{
  "dpkg_verify_output": "",
  "last_verify_date": "2026-12-21",
  "modified_usr_files": [],
  "schema_version": 1
}
EOF
                printf '{corrupt' > /dest/debian-root/.state/verify_state.json
                chmod 0600 /dest/debian-root/.state/verify_state.json
                """,
            )
            assert corrupt_setup.returncode == 0, corrupt_setup.stderr
            res_corrupt = _run_sysbackup(
                cid, now_iso="2026-12-25T05:17:00+08:00", verify="skip"
            )
            assert res_corrupt.returncode == 1
            assert "Invalid verify state JSON" in res_corrupt.stderr
            restore_state = _exec_sh(
                cid,
                "cp /tmp/orig_state.json /dest/debian-root/.state/verify_state.json && "
                "chmod 0600 /dest/debian-root/.state/verify_state.json",
            )
            assert restore_state.returncode == 0, restore_state.stderr

            # 6b. SnapshotId symlink targeting /etc (must fail closed and leave /etc untouched)
            tamper_snap = _exec_sh(
                cid,
                """
                ln -s /etc /dest/debian-root/2020-01-01_000000Z
                """,
            )
            assert tamper_snap.returncode == 0, tamper_snap.stderr
            res_snap_sym = _run_sysbackup(
                cid, now_iso="2026-12-26T05:17:00+08:00", verify="skip"
            )
            assert res_snap_sym.returncode == 1
            assert "not a real directory" in res_snap_sym.stderr
            assert _exec_sh(cid, "test -d /etc/systemd").returncode == 0
            (xfs_dir / "debian-root" / "2020-01-01_000000Z").unlink()

            # 6c. .in-progress symlink
            ip_sym = _exec_sh(
                cid,
                "rm -rf /dest/debian-root/.in-progress && "
                "ln -s /etc /dest/debian-root/.in-progress",
            )
            assert ip_sym.returncode == 0, ip_sym.stderr
            res_ip = _run_sysbackup(cid, now_iso="2026-12-27T05:17:00+08:00", verify="skip")
            assert res_ip.returncode == 1
            assert ".in-progress" in res_ip.stderr
            ip_clean = _exec_sh(cid, "rm -f /dest/debian-root/.in-progress")
            assert ip_clean.returncode == 0, ip_clean.stderr

            # 6d. Permissive 0755 & non-root owner
            perm_setup = _exec_sh(cid, "chmod 0755 /dest/debian-root")
            assert perm_setup.returncode == 0, perm_setup.stderr
            res_perm = _run_sysbackup(cid, now_iso="2026-12-28T05:17:00+08:00", verify="skip")
            assert res_perm.returncode == 1
            assert "0700" in res_perm.stderr

            owner_setup = _exec_sh(
                cid, "chmod 0700 /dest/debian-root && chown 1000:1000 /dest/debian-root"
            )
            assert owner_setup.returncode == 0, owner_setup.stderr
            res_owner = _run_sysbackup(
                cid, now_iso="2026-12-29T05:17:00+08:00", verify="skip"
            )
            assert res_owner.returncode == 1
            assert "uid 0" in res_owner.stderr

    def test_live_systemd_installer_sandboxing_and_restore_round_trip(
        self, podman_image: str, tmp_path: Path
    ) -> None:
        # Stage a mutable copy of the repo on host so we can inject poisoned __pycache__
        # and delete a dummy module between install.py runs without touching REPO_ROOT.
        repo_copy = tmp_path / "repo_copy"
        shutil.copytree(
            REPO_ROOT,
            repo_copy,
            ignore=shutil.ignore_patterns(".git", ".pytest_cache", ".ruff_cache", "__pycache__"),
        )
        poison_cache = repo_copy / "sysbackup" / "__pycache__"
        poison_cache.mkdir()
        (poison_cache / "poison.cpython-313.pyc").write_bytes(b"POISON_BYTECODE")
        (repo_copy / "sysbackup" / "dummy_upgrade_test.py").write_text(
            "DUMMY = 1\n", encoding="utf-8"
        )

        with (
            _xfs_host_dir() as xfs_dir,
            _running_container(
                podman_image,
                mounts=[f"{repo_copy}:/src:ro", f"{xfs_dir}:/dest"],
                extra_args=[
                    "--systemd=always",
                    "--cap-add=CAP_SYS_ADMIN",
                    "--cap-add=CAP_NET_ADMIN",
                ],
                command=("/sbin/init",),
            ) as cid,
        ):
            # Wait for systemd to initialize (accept running or degraded inside container)
            wait_sys = _exec_sh(
                cid,
                """
                i=0
                state=""
                while [ "$i" -lt 60 ]; do
                    state=$(systemctl is-system-running 2>/dev/null || true)
                    if [ "$state" = "running" ] || [ "$state" = "degraded" ]; then
                        exit 0
                    fi
                    i=$((i + 1))
                    sleep 0.5
                done
                echo "systemd did not become ready (last state=$state)" >&2
                exit 1
                """,
                timeout=60,
            )
            assert wait_sys.returncode == 0, wait_sys.stderr or wait_sys.stdout

            # Create custom files with metadata to verify live systemd backup + restore
            prep = _exec_sh(
                cid,
                """
                mkdir -p /etc/custom-svc /usr/local/bin /var/lib/newsvc
                echo "svc-cfg" > /etc/custom-svc/app.conf
                chmod 0640 /etc/custom-svc/app.conf
                echo "bin-payload" > /usr/local/bin/installed-tool
                chmod 0755 /usr/local/bin/installed-tool
                echo "xattr-val" > /var/lib/newsvc/state.dat
                setfattr -n user.tag -v "live-systemd" /var/lib/newsvc/state.dat
                setfacl -m u:_apt:r-- /var/lib/newsvc/state.dat
                chown 100:100 /var/lib/newsvc/state.dat
                mkdir -p /ext/Backup
                """,
            )
            assert prep.returncode == 0, prep.stderr

            # 1. First install.py run with poisoned __pycache__ in /src/sysbackup
            inst1 = _exec(cid, ["/src/install.py", "--on-calendar", "*-*-* 05:17:00"])
            assert inst1.returncode == 0, inst1.stderr

            chk1 = _exec_sh(
                cid,
                """
                test ! -e /usr/local/lib/sysbackup/sysbackup/__pycache__/poison.cpython-313.pyc
                test -f /usr/local/lib/sysbackup/sysbackup/dummy_upgrade_test.py
                test "$(stat -c '%u:%g:%a' /usr/local/lib/sysbackup/sysbackup)" = "0:0:755"
                test "$(stat -c '%u:%g:%a' /ext/Backup/debian-root)" = "0:0:700"
                """,
            )
            assert chk1.returncode == 0, chk1.stderr

            # 2. Customize /etc/sysbackup/config.toml to dest_root = "/dest/debian-root",
            # remove dummy_upgrade_test.py on host, and re-run install.py with 06:22:00
            (repo_copy / "sysbackup" / "dummy_upgrade_test.py").unlink()
            cust = _exec_sh(
                cid,
                """
                sed -i 's|/ext/Backup/debian-root|/dest/debian-root|' /etc/sysbackup/config.toml
                """,
            )
            assert cust.returncode == 0, cust.stderr

            inst2 = _exec(cid, ["/src/install.py", "--on-calendar", "*-*-* 06:22:00"])
            assert inst2.returncode == 0, inst2.stderr

            chk2 = _exec_sh(
                cid,
                """
                test ! -e /usr/local/lib/sysbackup/sysbackup/dummy_upgrade_test.py
                grep -q 'dest_root = "/dest/debian-root"' /etc/sysbackup/config.toml
                grep -q 'dest_root = "/ext/Backup/debian-root"' /etc/sysbackup/config.toml.example
                grep -q 'ReadWritePaths=/dest/debian-root' /etc/systemd/system/sysbackup.service
                grep -q 'OnCalendar=\\*-\\*-\\* 06:22:00' /etc/systemd/system/sysbackup.timer
                systemctl list-timers sysbackup.timer --no-pager | grep -q 'sysbackup.timer'
                """,
            )
            assert chk2.returncode == 0, chk2.stderr

            # 3. Trigger live systemd service under full sandboxing and verify journalctl logs
            run_svc = _exec_sh(
                cid,
                """
                systemctl start sysbackup.service
                test -L /dest/debian-root/latest
                test -f /dest/debian-root/latest/etc/custom-svc/app.conf
                test -f /dest/debian-root/latest/usr/local/bin/installed-tool
                test -f /dest/debian-root/latest/var/lib/newsvc/state.dat
                test -s /dest/debian-root/latest/var/backups/system-state/rsync-changes.log
                journalctl -u sysbackup.service --no-pager | grep -q "Completed backup"
                journalctl -u sysbackup.service --no-pager | grep -q "Number of files:"
                """,
                timeout=180,
            )
            assert run_svc.returncode == 0, run_svc.stderr or run_svc.stdout

            # 4. Restore round-trip to a fresh directory inside the container
            restore = _exec_sh(
                cid,
                """
                SNAP=/dest/debian-root/latest
                RESTORE=/tmp/restore-root
                mkdir -p "$RESTORE/etc" "$RESTORE/usr/local" "$RESTORE/var/lib"
                rsync -aAXH --numeric-ids "$SNAP/etc/custom-svc" "$RESTORE/etc/"
                rsync -aAXH --numeric-ids "$SNAP/usr/local/bin" "$RESTORE/usr/local/"
                rsync -aAXH --numeric-ids "$SNAP/var/lib/newsvc" "$RESTORE/var/lib/"

                test "$(cat "$RESTORE/etc/custom-svc/app.conf")" = "svc-cfg"
                test "$(stat -c '%a' "$RESTORE/etc/custom-svc/app.conf")" = "640"
                test "$(cat "$RESTORE/usr/local/bin/installed-tool")" = "bin-payload"
                test "$(stat -c '%a' "$RESTORE/usr/local/bin/installed-tool")" = "755"
                test "$(stat -c '%u:%g' "$RESTORE/var/lib/newsvc/state.dat")" = "100:100"
                rtag=$(getfattr -n user.tag --only-values "$RESTORE/var/lib/newsvc/state.dat")
                test "$rtag" = "live-systemd"
                getfacl -p "$RESTORE/var/lib/newsvc/state.dat" | grep -q "user:_apt:r--"
                """,
            )
            assert restore.returncode == 0, restore.stderr
