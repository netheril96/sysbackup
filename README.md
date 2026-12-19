# sysbackup

Generic Debian root customization backup using XFS Copy-on-Write (CoW) reflinks, weekly `dpkg --verify` modified-file tracking, atomic snapshot publication, and GFS retention.

## Design Overview

- **Zero app-specific allowlists**: Backs up `/` on a single filesystem (`--one-file-system`), automatically capturing `/etc`, `/usr/local`, `/opt`, `/srv`, `/root`, `/var/spool`, and `/var/lib/<service>` while excluding separate mountpoints (`/ext`, `/boot/efi`, `/proc`, `/sys`, `/dev`, `/run`, `/tmp`) and generic ephemeral caches (`/var/cache`, `/var/log`, `/var/tmp`, `/var/lib/apt`, `/var/lib/dpkg`, `/var/lib/swcatalog`, `/var/lib/containers`, `/var/lib/systemd/coredump`).
- **Stock `/usr` exclusion with modified-file preservation**: Excludes `/usr/**` except `/usr/local/***` and any `.deb`-owned files under `/usr` modified in place (`M` or `5` in `dpkg --verify --verify-format=rpm`).
- **Weekly `dpkg --verify`**: Runs `dpkg --verify --verify-format=rpm` once per week (default Sunday, `weekday = 6`) and on the first run, persisting the modified `/usr` path list and raw output atomically in `.state/verify_state.json`. Daily runs reuse this persisted state without paying the ~3-minute checksum scan.
- **XFS CoW snapshots & atomic publish**: Clones `latest` via `cp -a -T --reflink=always`, syncs into `.in-progress/`, writes system manifests into `var/backups/system-state/`, and publishes atomically via `os.rename`, `os.replace` on `latest`, and `fsync`.
- **GFS retention**: Keeps configurable `daily` (`7`), `weekly` (`4`), and `monthly` (`6`) buckets in the configured timezone (`Asia/Shanghai` by default), never pruning the newly published snapshot or future-dated snapshots under backward clock skew.

## Installation (Root-Owned Systemd Service)

Review `config.toml` first, then install as `root` via `install.py` (which copies `.py` files only, compiles bytecode as `root`, installs `/etc/sysbackup/config.toml` if absent, synchronizes `ReadWritePaths=` in `sysbackup.service`, and enables `sysbackup.timer`):

```bash
sudo ./install.py
# Optional schedule override (default: *-*-* 05:17:00):
sudo ./install.py --on-calendar "*-*-* 04:30:00"
```

After installation, edit `/etc/sysbackup/config.toml` as needed; re-running `sudo ./install.py` preserves `/etc/sysbackup/config.toml`, updates `/etc/sysbackup/config.toml.example`, and keeps `ReadWritePaths=` synchronized with `dest_root`.

## Manual Usage & Inspection

```bash
# Strictly read-only simulation (no lock, no disk writes)
sudo PYTHONPATH=/usr/local/lib/sysbackup /usr/bin/python3 -sP -m sysbackup --config /etc/sysbackup/config.toml --dry-run

# Run an immediate backup with forced dpkg --verify and debug logs
sudo PYTHONPATH=/usr/local/lib/sysbackup /usr/bin/python3 -sP -m sysbackup --config /etc/sysbackup/config.toml --verify force --log-level debug

# Skip dpkg --verify for a fast ad-hoc snapshot
sudo PYTHONPATH=/usr/local/lib/sysbackup /usr/bin/python3 -sP -m sysbackup --config /etc/sysbackup/config.toml --verify skip
```

### Inspecting Logs & Snapshot Manifests

- **Systemd journal**: `journalctl -u sysbackup.service -n 200 --no-pager`
- **Timer status**: `systemctl list-timers sysbackup.timer`
- **Per-snapshot manifests** (`/ext/Backup/debian-root/latest/var/backups/system-state/`):
  - `apt-manual.txt`, `apt-hold.txt`, `dpkg-selections.txt`, `systemd-enabled.txt`
  - `dpkg-verify.txt` (present in every snapshot)
  - `rsync-changes.log` (full `rsync --itemize-changes --stats` output)
  - `manifest-meta.json` (`schema_version`, `snapshot_id`, `run_timestamp`, `elapsed_seconds`, `rsync_exit_code`, `verify_ran`, `last_verify_date`)

## Bare-Metal Debian Restore Procedure

1. Perform a minimal base Debian installation matching the target release and boot into it (or mount the target root filesystem under `/mnt/restore`).
2. Locate the desired snapshot (for example `/ext/Backup/debian-root/latest/`):
   ```bash
   SNAP=/ext/Backup/debian-root/latest
   STATE="$SNAP/var/backups/system-state"
   ```
3. Reinstall recorded packages and hold states:
   ```bash
   dpkg --set-selections < "$STATE/dpkg-selections.txt"
   apt-get update
   apt-get dselect-upgrade
   xargs -r apt-mark manual < "$STATE/apt-manual.txt"
   xargs -r apt-mark hold < "$STATE/apt-hold.txt"
   ```
4. Review and restore customized files (preserving permissions, ACLs, xattrs, and numeric IDs; verify `/etc/fstab` UUIDs and bootloader configuration before rebooting):
   ```bash
   rsync -aAXH --numeric-ids "$SNAP/etc/" /etc/
   rsync -aAXH --numeric-ids "$SNAP/usr/local/" /usr/local/
   # Restore selected service state directories (e.g. /opt, /srv, /root, /var/lib/<service>):
   rsync -aAXH --numeric-ids "$SNAP/opt/" /opt/
   rsync -aAXH --numeric-ids "$SNAP/srv/" /srv/
   ```
5. Re-enable systemd units listed in `$STATE/systemd-enabled.txt`, verify `dpkg-verify.txt` for any modified `/usr` files you still want applied, regenerate initramfs/GRUB if `/etc` boot files changed, and reboot.
