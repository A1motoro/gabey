"""Reject native transfer responses that cannot safely populate a cached range."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "waymo_downloader", Path(__file__).resolve().parents[1] / "waymo/womd_dl.py"
)
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


@pytest.mark.parametrize(
    ("body", "metadata", "returncode", "accepted"),
    [
        (b"abcd", b"206|bytes 8-11/100", 0, True),
        (b"abcd", b"200|bytes 8-11/100", 0, False),
        (b"abcd", b"206|bytes 0-3/100", 0, False),
        (b"abc", b"206|bytes 8-11/100", 0, False),
        (b"abcd", b"206|bytes 8-11/100", 28, False),
    ],
)
def test_native_range_validation(monkeypatch, body, metadata, returncode, accepted):
    calls = []
    monkeypatch.setattr(downloader, "CURL", "curl")
    monkeypatch.setattr(downloader, "TOKEN", SimpleNamespace(value=lambda: "private-test-token"))
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            stdout=body + b"\nCODEX_RANGE:" + metadata, stderr=b"", returncode=returncode
        )

    monkeypatch.setattr(downloader.subprocess, "run", run)
    if accepted:
        assert downloader.fetch_chunk(downloader.object_url("training", 44, 1000), 8, 4, 1) == body
    else:
        with pytest.raises(RuntimeError, match="Native range download failed"):
            downloader.fetch_chunk(downloader.object_url("training", 44, 1000), 8, 4, 1)
    command, kwargs = calls[0]
    assert "private-test-token" not in " ".join(command)
    assert b"private-test-token" in kwargs["input"]


def test_native_retry_uses_alternate_google_endpoint(monkeypatch):
    urls = []
    monkeypatch.setattr(downloader, "CURL", "curl")
    monkeypatch.setattr(downloader, "TOKEN", SimpleNamespace(value=lambda: "private-test-token"))
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)

    def run(command, **kwargs):
        urls.append(command[-1])
        if len(urls) == 1:
            return SimpleNamespace(stdout=b"", stderr=b"timeout", returncode=28)
        return SimpleNamespace(
            stdout=b"abcd\nCODEX_RANGE:206|bytes 8-11/100", stderr=b"", returncode=0
        )

    monkeypatch.setattr(downloader.subprocess, "run", run)
    assert downloader.fetch_chunk(downloader.object_url("training", 44, 1000), 8, 4, 2) == b"abcd"
    assert urls[0].startswith("https://storage.googleapis.com/")
    assert urls[1].startswith("https://www.googleapis.com/download/storage/v1/")


def test_sdk_is_discovered_from_path(monkeypatch):
    monkeypatch.setattr(downloader.shutil, "which", lambda name: "/sdk/" + name)
    assert downloader.gcloud_command().startswith("/sdk/gcloud")


@pytest.mark.skipif(downloader.os.name != "nt", reason="Windows SDK installation fallback")
def test_sdk_windows_install_location_is_not_user_specific(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.shutil, "which", lambda _: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    candidate = tmp_path / "Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd"
    candidate.parent.mkdir(parents=True)
    candidate.write_text("@echo off")
    assert downloader.gcloud_command() == str(candidate)


def test_missing_sdk_reports_actionable_error(monkeypatch):
    monkeypatch.setattr(downloader.shutil, "which", lambda _: None)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    with pytest.raises(RuntimeError, match="Install Google Cloud SDK"):
        downloader.gcloud_command()


@pytest.mark.parametrize("version,supported", [("7.81.0", False), ("8.13.0", True)])
def test_curl_header_support_is_checked_before_downloading(monkeypatch, version, supported):
    monkeypatch.setattr(
        downloader.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=f"curl {version}"),
    )
    assert downloader.compatible_curl("curl") == ("curl" if supported else None)


@pytest.mark.parametrize("existing", [None, b"", b"ab", b"abcdefgh", b"abcd"])
def test_existing_shard_is_skipped_only_when_remote_size_matches(monkeypatch, tmp_path, existing):
    final = tmp_path / "validation.tfrecord-00000-of-00150"
    if existing is not None:
        final.write_bytes(existing)
    sizes, transfers = [], []

    def remote_size(url):
        sizes.append(url)
        return 4

    def fetch_chunk(url, offset, length):
        transfers.append((url, offset, length))
        return b"abcd"[offset : offset + length]

    monkeypatch.setattr(sys, "argv", ["womd_dl", "--count", "1", "--out", str(tmp_path)])
    monkeypatch.setattr(downloader, "Token", lambda: None)
    monkeypatch.setattr(downloader, "compatible_curl", lambda _: None)
    monkeypatch.setattr(downloader, "remote_size", remote_size)
    monkeypatch.setattr(downloader, "fetch_chunk", fetch_chunk)
    assert downloader.main() == 0
    assert sizes == [downloader.object_url("validation", 0, 150)]
    assert len(transfers) == (0 if existing == b"abcd" else 1)
    assert final.read_bytes() == b"abcd"


def test_existing_shard_is_preserved_when_repair_download_fails(monkeypatch, tmp_path):
    final = tmp_path / "validation.tfrecord-00000-of-00150"
    final.write_bytes(b"ab")

    def fail(*args):
        raise OSError("test transfer failure")

    monkeypatch.setattr(sys, "argv", ["womd_dl", "--count", "1", "--out", str(tmp_path)])
    monkeypatch.setattr(downloader, "Token", lambda: None)
    monkeypatch.setattr(downloader, "compatible_curl", lambda _: None)
    monkeypatch.setattr(downloader, "remote_size", lambda _: 4)
    monkeypatch.setattr(downloader, "fetch_chunk", fail)
    assert downloader.main() == 1
    assert final.read_bytes() == b"ab"
    assert final.with_suffix(final.suffix + ".part").is_file()
