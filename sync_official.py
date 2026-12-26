"""Synchronize the official FrontierOR toolkit from the `official_starter` submodule."""

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
OFFICIAL_DIR = PROJECT_DIR / "official_starter"

SYNC_DIRS = [
    ("toolkit", "toolkit"),
]

REFERENCE_FILES = [
    ".python-version",
    ".env.example",
    "frontieror.toml",
    "pyproject.toml",
]

IGNORED_NAMES = {"__pycache__", ".pytest_cache", ".DS_Store"}
IGNORED_SUFFIXES = {".pyc"}


def _iter_files(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in IGNORED_NAMES for part in rel.parts) or path.suffix in IGNORED_SUFFIXES:
            continue
        if path.is_file():
            files.append(rel)
    return files


def sync_dir(src_root: Path, dst_root: Path, check_only: bool = False) -> bool:
    """Mirror `src_root` into `dst_root`. Returns True if any difference was found/applied."""
    if not src_root.is_dir():
        raise FileNotFoundError(
            f"Missing {src_root.relative_to(PROJECT_DIR)}. Run `git submodule update --init --recursive` first."
        )

    changed = False
    src_files = set(_iter_files(src_root))
    dst_files = set(_iter_files(dst_root)) if dst_root.is_dir() else set()

    for rel in sorted(src_files):
        src = src_root / rel
        dst = dst_root / rel
        if dst.is_file() and filecmp.cmp(src, dst, shallow=False):
            continue
        action = "Would copy" if check_only else "Copying"
        print(f"{action} {src.relative_to(PROJECT_DIR)} -> {dst.relative_to(PROJECT_DIR)}")
        if not check_only:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        changed = True

    for rel in sorted(dst_files - src_files):
        dst = dst_root / rel
        action = "Would remove stale" if check_only else "Removing stale"
        print(f"{action} {dst.relative_to(PROJECT_DIR)}")
        if not check_only:
            dst.unlink()
        changed = True

    return changed


def check_reference_files() -> None:
    """Report diffs on starter config templates (never overwritten automatically)."""
    for name in REFERENCE_FILES:
        src = OFFICIAL_DIR / name
        dst = PROJECT_DIR / name
        if not src.is_file():
            continue
        if not dst.is_file():
            print(f"[note] {name} exists in official_starter/ but not in project root.")
        elif not filecmp.cmp(src, dst, shallow=False):
            print(f"[note] {name} differs from official_starter/{name} (expected if customized).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync official FrontierOR toolkit from official_starter submodule.")
    parser.add_argument("--check", action="store_true", help="Report out-of-sync files without modifying anything.")
    args = parser.parse_args()

    updated = False
    for src_rel, dst_rel in SYNC_DIRS:
        if sync_dir(OFFICIAL_DIR / src_rel, PROJECT_DIR / dst_rel, check_only=args.check):
            updated = True

    check_reference_files()

    if not updated:
        print("Official toolkit is up-to-date with official_starter.")
        return 0
    if args.check:
        print("Official toolkit is out of sync. Run `python3 sync_official.py` to update.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
