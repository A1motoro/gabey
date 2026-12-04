"""Parallel range downloader for Waymo Open Motion Dataset shards (GCS).

Why not gsutil / gcloud storage: on this machine they measure ~0.7 MB/s while
16 parallel HTTP range requests reach ~17 MB/s. This script keeps N streams busy
across all requested shards, supports resume, and retries on flaky links.

Usage:
    python waymo/womd_dl.py --split training --total 1000 --first 0 --count 1
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "https://storage.googleapis.com/waymo_open_dataset_motion_v_1_2_0/uncompressed/scenario"


def gcloud_command() -> str:
    """Find the SDK without embedding a developer's home directory."""
    found = shutil.which("gcloud.cmd" if os.name == "nt" else "gcloud")
    if found:
        return found
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        candidate = (
            Path(os.environ["LOCALAPPDATA"]) / "Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd"
        )
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError("Install Google Cloud SDK and add gcloud to PATH before downloading")


def get_token() -> str:
    command = [gcloud_command(), "auth", "print-access-token"]
    out = subprocess.run(
        ["cmd", "/c", *command] if os.name == "nt" else command,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip().splitlines()[-1]


class Token:
    """Thread-safe, auto-refreshing OAuth bearer token."""

    def __init__(self) -> None:
        self._tok = get_token()
        self._lock = threading.Lock()

    def value(self) -> str:
        return self._tok

    def refresh(self) -> str:
        with self._lock:
            self._tok = get_token()
            return self._tok


TOKEN = None  # init in main (after arg parse)
CURL = shutil.which("curl.exe" if os.name == "nt" else "curl")


def compatible_curl(command: str | None) -> str | None:
    """Older curl cannot return Content-Range via --write-out; use urllib instead."""
    if command is None:
        return None
    try:
        result = subprocess.run([command, "--version"], capture_output=True, text=True, timeout=5)
        match = re.search(r"\bcurl (\d+)\.(\d+)\.(\d+)", result.stdout)
        if match and tuple(map(int, match.groups())) >= (7, 84, 0):
            return command
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def object_url(split: str, index: int, total: int) -> str:
    name = f"{split}.tfrecord-{index:05d}-of-{total:05d}"
    return f"{BUCKET}/{split}/{name}"


def remote_size(url: str, retries: int = 5) -> int:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"Authorization": "Bearer " + TOKEN.value(), "Range": "bytes=0-0"}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                cr = r.headers.get("Content-Range", "")
            return int(cr.rsplit("/", 1)[-1])
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 401:
                TOKEN.refresh()
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"cannot size {url}: {last}")


def fetch_chunk(url: str, offset: int, length: int, retries: int = 6) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            request_url = url
            if attempt % 2:
                bucket, object_path = urllib.parse.urlsplit(url).path.lstrip("/").split("/", 1)
                encoded = urllib.parse.quote(object_path, safe="")
                request_url = (
                    f"https://www.googleapis.com/download/storage/v1/b/{bucket}"
                    f"/o/{encoded}?alt=media"
                )
            if CURL:
                # Keep bearer credentials off the process command line and filesystem.
                config = 'header = "Authorization: Bearer ' + TOKEN.value() + '"\n'
                result = subprocess.run(
                    [
                        CURL,
                        "--config",
                        "-",
                        "--silent",
                        "--show-error",
                        "--fail",
                        "--location",
                        "--range",
                        f"{offset}-{offset + length - 1}",
                        "--connect-timeout",
                        "30",
                        "--max-time",
                        "60",
                        "--speed-limit",
                        "131072",
                        "--speed-time",
                        "15",
                        "--max-filesize",
                        str(length),
                        "--write-out",
                        "\nCODEX_RANGE:%{http_code}|%header{content-range}",
                        request_url,
                    ],
                    input=config.encode(),
                    capture_output=True,
                )
                body, separator, metadata = result.stdout.rpartition(b"\nCODEX_RANGE:")
                status, _, content_range = metadata.decode(errors="replace").partition("|")
                if status == "401":
                    TOKEN.refresh()
                expected_range = f"bytes {offset}-{offset + length - 1}"
                if (
                    result.returncode
                    or not separator
                    or status != "206"
                    or content_range.split("/")[0] != expected_range
                    or len(body) != length
                ):
                    raise OSError(
                        f"Native range download failed (HTTP {status}, "
                        f"{len(body)}/{length} bytes): "
                        + result.stderr.decode(errors="replace")[:200]
                    )
                return body
            req = urllib.request.Request(
                request_url,
                headers={
                    "Authorization": "Bearer " + TOKEN.value(),
                    "Range": f"bytes={offset}-{offset + length - 1}",
                },
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                expected_range = f"bytes {offset}-{offset + length - 1}"
                if (
                    r.status != 206
                    or r.headers.get("Content-Range", "").split("/")[0] != expected_range
                ):
                    raise OSError("Server returned an unexpected byte range")
                blocks, remaining = [], length
                while remaining:
                    d = r.read(min(262144, remaining))
                    if not d:
                        break
                    blocks.append(d)
                    remaining -= len(d)
                buf = b"".join(blocks)
            if len(buf) != length:
                raise OSError(f"short read {len(buf)}/{length}")
            return buf
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 401:
                TOKEN.refresh()
            time.sleep(min(2**attempt, 20))
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"chunk {offset}+{length} failed on {url}: {last}")


def load_completed_chunks(part: Path, progress: Path, size: int, chunk_size: int) -> dict:
    """Resume only ranges whose cached bytes still match their recorded hashes."""
    if not part.is_file() or part.stat().st_size != size or not progress.is_file():
        return {}
    try:
        state = json.loads(progress.read_text(encoding="utf-8"))
        if state["size"] != size or state["chunk_size"] != chunk_size:
            return {}
        verified = {}
        with part.open("rb") as handle:
            for offset_text, checksum in state["chunks"].items():
                offset = int(offset_text)
                if offset < 0 or offset >= size or offset % chunk_size:
                    continue
                handle.seek(offset)
                data = handle.read(min(chunk_size, size - offset))
                if hashlib.sha256(data).hexdigest() == checksum:
                    verified[str(offset)] = checksum
        return verified
    except (ValueError, KeyError, OSError, TypeError):
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--total", type=int, default=150, help="number of shards in the split")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args()

    global TOKEN, CURL
    CURL = compatible_curl(CURL)
    TOKEN = Token()

    out = args.out or Path("waymo/v1.2") / args.split
    out.mkdir(parents=True, exist_ok=True)
    CHUNK = args.chunk_mb * 1024 * 1024

    targets = []
    sizes = {}
    print(f"resolving sizes for {args.count} shard(s)...")
    for idx in range(args.first, args.first + args.count):
        final = out / f"{args.split}.tfrecord-{idx:05d}-of-{args.total:05d}"
        url = object_url(args.split, idx, args.total)
        size = remote_size(url)
        if size <= 0:
            raise ValueError(f"Invalid remote size for {final.name}: {size}")
        if final.is_file() and final.stat().st_size == size:
            print(f"[skip] {final.name} matches remote size ({size:,} bytes)")
            continue
        if final.is_file():
            print(f"[repair] {final.name}: {final.stat().st_size:,}/{size:,} bytes")
        targets.append((idx, url, final))
        sizes[idx] = size
        print(f"  {final.name}: {size:,} bytes")

    if not targets:
        print("nothing to do")
        return 0

    progress_dir = out / ".download-progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    completed = {}
    cached_bytes = 0
    for idx, _url, final in targets:
        part = final.with_suffix(final.suffix + ".part")
        progress = progress_dir / (final.name + ".json")
        completed[idx] = load_completed_chunks(part, progress, sizes[idx], CHUNK)
        if not part.exists() or part.stat().st_size != sizes[idx]:
            with part.open("wb") as handle:
                handle.truncate(sizes[idx])
        cached_bytes += sum(min(CHUNK, sizes[idx] - int(off)) for off in completed[idx])
    tasks = []
    for idx, url, final in targets:
        n = sizes[idx]
        for off in range(0, n, CHUNK):
            if str(off) not in completed[idx]:
                tasks.append((idx, url, final, off, min(CHUNK, n - off)))
    # Spread active connections across objects rather than filling one object first.
    tasks.sort(key=lambda task: (task[3], task[0]))

    done_bytes = cached_bytes
    lock = threading.Lock()
    started = time.time()

    def work(task):
        nonlocal done_bytes
        idx, url, final, off, length = task
        data = fetch_chunk(url, off, length)
        part = final.with_suffix(final.suffix + ".part")
        with open(part, "r+b") as fh:
            fh.seek(off)
            fh.write(data)
        with lock:
            done_bytes += length
            completed[idx][str(off)] = hashlib.sha256(data).hexdigest()
            progress = progress_dir / (final.name + ".json")
            temporary = progress.with_suffix(".json.part")
            temporary.write_text(
                json.dumps({"size": sizes[idx], "chunk_size": CHUNK, "chunks": completed[idx]}),
                encoding="utf-8",
            )
            os.replace(temporary, progress)
        return length

    total_bytes = sum(sizes[i] for i, _, _ in targets)
    stop = threading.Event()

    def reporter():
        last, last_t = cached_bytes, time.time()
        while not stop.wait(5):
            with lock:
                cur = done_bytes
            now = time.time()
            inst = (cur - last) / 1e6 / max(now - last_t, 1e-9)
            last, last_t = cur, now
            pct = 100 * cur / total_bytes
            print(
                f"  {cur / 1e6:8.1f}/{total_bytes / 1e6:.1f} MB  {pct:5.1f}%  {inst:5.1f} MB/s",
                flush=True,
            )

    th = threading.Thread(target=reporter, daemon=True)
    th.start()

    errors = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(work, t): t for t in tasks}
        for fut in cf.as_completed(futs):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                errors.append(futs[fut])
                print(f"  [fail] {e}", flush=True)

    stop.set()
    elapsed = time.time() - started

    if errors:
        print(f"{len(errors)} chunk(s) failed; re-run to resume")
        return 1

    for idx, _url, final in targets:
        part = final.with_suffix(final.suffix + ".part")
        if part.stat().st_size != sizes[idx]:
            print(f"[warn] size mismatch for {final.name}")
            continue
        os.replace(part, final)
        print(f"[ok] {final.name}  {sizes[idx]:,} bytes")

    transferred = done_bytes - cached_bytes
    print(
        f"done: {total_bytes / 1e6:.0f} MB total, {cached_bytes / 1e6:.0f} MB resumed, "
        f"{transferred / 1e6:.0f} MB downloaded in {elapsed:.0f}s "
        f"({transferred / 1e6 / max(elapsed, 1e-9):.1f} MB/s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
