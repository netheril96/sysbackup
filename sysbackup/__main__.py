"""Module entrypoint for `python3 -m sysbackup`."""

from __future__ import annotations

from sysbackup.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
