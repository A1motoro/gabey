"""Download the published Waymo handoff, preserve existing inputs, and verify all sources."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = "data/plan3_waymo_handoff"
DATA_FILES = ("waymo_train_scene_safe.npz", "frozen_validation.npz", "manifest.json")
ZIP_MEMBERS = {f"{DATA_DIR}/{name}" for name in DATA_FILES} | {
    "PLAN3_HANDOFF.md",
    "verify_plan3_handoff.py",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack_data(path, destination, expected_sha):
    """Extract only the three dataset files after checking the archive and existing inputs."""
    if sha256(path) != expected_sha:
        raise ValueError("Archive SHA256 differs from the published handoff")
    destination = Path(destination).resolve()
    with ZipFile(path) as archive:
        if set(archive.namelist()) != ZIP_MEMBERS or len(archive.namelist()) != len(ZIP_MEMBERS):
            raise ValueError("Unexpected archive members")
        manifest_bytes = archive.read(f"{DATA_DIR}/manifest.json")
        manifest = json.loads(manifest_bytes)
        expected = {
            "waymo_train_scene_safe.npz": manifest["files"]["waymo_train"]["sha256"],
            "frozen_validation.npz": manifest["files"]["waymo_val"]["sha256"],
            "manifest.json": hashlib.sha256(manifest_bytes).hexdigest(),
        }
        plans = []
        for name in DATA_FILES:
            target = destination / DATA_DIR / name
            if destination not in target.resolve().parents:
                raise ValueError("Dataset path escapes the selected destination")
            if target.exists():
                if not target.is_file() or sha256(target) != expected[name]:
                    raise FileExistsError(
                        f"Existing input differs: {target}; use a clean destination"
                    )
            else:
                plans.append((name, target))
        for name, target in plans:
            target.parent.mkdir(parents=True, exist_ok=True)
            pending = target.with_name(target.name + ".partial")
            with archive.open(f"{DATA_DIR}/{name}") as source, pending.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            if sha256(pending) != expected[name]:
                raise ValueError(f"Extracted input hash differs: {name}")
            os.replace(pending, target)


def download(info, target):
    if target.is_file() and sha256(target) == info["sha256"]:
        return
    if target.exists():
        raise FileExistsError(f"Existing archive differs: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + ".partial")
    offset = pending.stat().st_size if pending.exists() else 0
    if offset == info["bytes"]:
        if sha256(pending) != info["sha256"]:
            raise ValueError(f"Complete partial archive has a wrong checksum: {pending}")
        os.replace(pending, target)
        return
    if offset > info["bytes"]:
        raise ValueError("Partial archive exceeds the expected size")
    headers = {"User-Agent": "gabey-plan3-handoff"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(info["url"], headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        if offset and response.status == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-"):
                raise ValueError("Server returned an unexpected resume range")
        elif response.status == 200:
            offset = 0
        else:
            raise ValueError(f"Unexpected download status: {response.status}")
        mode = "ab" if offset else "wb"
        last_report = offset
        with pending.open(mode) as output:
            while block := response.read(1024 * 1024):
                output.write(block)
                offset += len(block)
                if offset > info["bytes"]:
                    raise ValueError("Download exceeds the expected size")
                if offset - last_report >= 64 * 1024 * 1024:
                    print(f"Downloaded {offset / 1e6:.1f}/{info['bytes'] / 1e6:.1f} MB", flush=True)
                    last_report = offset
    if offset != info["bytes"] or sha256(pending) != info["sha256"]:
        raise ValueError(
            "Incomplete or corrupted download; rerun to resume, or replace its partial file"
        )
    os.replace(pending, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Verify and unpack an already downloaded ZIP")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    info = json.loads(
        (ROOT / "artifacts/plan3_team_handoff/release.json").read_text(encoding="utf-8")
    )
    path = args.archive or args.root / DATA_DIR / info["asset_name"]
    if not args.archive:
        download(info, path)
    unpack_data(path, args.root, info["sha256"])
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "verify_plan3_handoff.py"),
            "--root",
            str(args.root),
            "--lidar-dir",
            str(ROOT / "data/plan3_run4"),
        ],
        check=True,
    )
    print("PLAN3_HANDOFF_READY: inputs verified; follow PLAN3_HANDOFF.md to train", flush=True)


if __name__ == "__main__":
    main()
