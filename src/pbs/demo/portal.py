"""Run known experiment scripts in isolation and keep atomic last-good archives."""

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from pbs.demo.portal_catalog import Experiment

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOTS = Path(__file__).with_name("snapshots.zip")
ARTIFACT_TYPES = {
    ".csv": "text/csv",
    ".json": "application/json",
    ".md": "text/plain",
    ".png": "image/png",
}


def collect_artifacts(experiment, output):
    artifacts = {}
    for pattern in experiment.sources:
        for path in sorted(output.glob(pattern)):
            candidates = sorted(path.iterdir()) if path.is_dir() else (path,)
            for item in candidates:
                if item.suffix in ARTIFACT_TYPES and item.is_file() and item.stat().st_size:
                    artifacts[item.name] = item
    return artifacts


class ExperimentRuns:
    def __init__(self, root=ROOT, *, timeout=240):
        self.root = Path(root)
        self.cache = self.root / "outputs" / "logs" / "experiment-portal"
        self.timeout = timeout
        self.lock = threading.RLock()
        self.states = {}
        self.progress_files = {}
        self.children = set()
        self.closing = False
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="experiment")

    def start(self, experiment: Experiment):
        with self.lock:
            state = self.states.get(experiment.id, {}).get("status")
            if experiment.script and not self.closing and state not in {"queued", "running"}:
                self.states[experiment.id] = {"status": "queued"}
                self.pool.submit(self._run, experiment)
            return self.status(experiment)

    def status(self, experiment: Experiment, *, snapshot=False):
        with self.lock:
            state = self.states.get(experiment.id, {"status": "idle"})
            status = state["status"] if experiment.script else experiment.availability
            source = "snapshot" if snapshot else state.get("source")
            files = self._files(experiment, source)
            namespace = "snapshot/" if snapshot else ""
            progress = None
            if status == "running" and not snapshot and experiment.id in self.progress_files:
                try:
                    progress = json.loads(
                        self.progress_files[experiment.id].read_text(encoding="utf-8")
                    )
                except FileNotFoundError:
                    pass
            return {
                "status": status,
                "progress": progress,
                "source": source,
                "message": state.get("message"),
                "timeout_seconds": state.get("timeout_seconds"),
                "files": [
                    {
                        "name": name,
                        "url": f"/api/portal/{experiment.id}/{namespace}files/{quote(name)}",
                    }
                    for name in files
                ],
            }

    def artifact(self, experiment: Experiment, name: str, *, snapshot=False):
        with self.lock:
            source = "snapshot" if snapshot else self.states.get(experiment.id, {}).get("source")
            archive_path, prefix = self._archive_location(experiment, source)
            suffix = Path(name).suffix
            if Path(name).name != name or suffix not in ARTIFACT_TYPES:
                return None
            try:
                if archive_path is not None:
                    with ZipFile(archive_path) as archive:
                        data = archive.read(f"{prefix}{name}")
                else:
                    path = self._files(experiment, source).get(name)
                    if path is None:
                        return None
                    data = path.read_bytes()
            except (OSError, KeyError, BadZipFile):
                return None
            return data, ARTIFACT_TYPES[suffix]

    def _archive_location(self, experiment, source):
        if source in {"live", "cache"}:
            return self.cache / f"{experiment.id}.zip", ""
        if source == "snapshot":
            return SNAPSHOTS, f"{experiment.id}/"
        return None, ""

    def _files(self, experiment, source):
        archive_path, prefix = self._archive_location(experiment, source)
        if archive_path is not None:
            try:
                with ZipFile(archive_path) as archive:
                    return {
                        Path(item.filename).name: item.filename
                        for item in archive.infolist()
                        if item.filename.startswith(prefix)
                        and item.file_size
                        and Path(item.filename).suffix in ARTIFACT_TYPES
                    }
            except (OSError, BadZipFile):
                return {}
        if source == "repository":
            return collect_artifacts(experiment, self.root / "outputs")
        return {}

    def _run(self, experiment):
        with self.lock:
            self.states[experiment.id] = {"status": "running"}
        try:
            self._execute(experiment)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            logging.warning("Experiment %s failed: %s", experiment.id, error)
            if isinstance(error, subprocess.CalledProcessError) and error.stdout:
                logging.warning("Experiment output:\n%s", error.stdout[-4000:])
            timed_out = isinstance(error, subprocess.TimeoutExpired)
            if timed_out:
                message = f"Run exceeded {self.timeout} seconds."
            else:
                message = "The experiment failed. See the server terminal for details."
            with self.lock:
                source = next(
                    (
                        source
                        for source in ("cache", "snapshot", "repository")
                        if self._files(experiment, source)
                    ),
                    None,
                )
                self.states[experiment.id] = {
                    "status": "fallback" if source else "error",
                    "source": source,
                    "message": message,
                    "timeout_seconds": self.timeout if timed_out else None,
                }
        else:
            with self.lock:
                self.states[experiment.id] = {"status": "ready", "source": "live"}

    def _execute(self, experiment):
        self.cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="run-", dir=self.cache) as directory:
            work = Path(directory)
            shutil.copytree(
                self.root / "experiments",
                work / "experiments",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            for relative in experiment.inputs:
                target = work / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.root / relative, target)
            fixtures = self.root / "tests" / "fixtures"
            if fixtures.is_dir():
                shutil.copytree(fixtures, work / "tests" / "fixtures")
            for subdir in ("logs", "figures"):
                (work / "outputs" / subdir).mkdir(parents=True)
            try:
                self._run_script(work, experiment)
            finally:
                with self.lock:
                    self.progress_files.pop(experiment.id, None)
            artifacts = collect_artifacts(experiment, work / "outputs")
            if not artifacts:
                raise RuntimeError("The experiment did not produce artifacts.")
            pending = work / "artifacts.zip"
            with ZipFile(pending, "w", ZIP_DEFLATED) as archive:
                for name, path in artifacts.items():
                    archive.write(path, name)
            pending.replace(self.cache / f"{experiment.id}.zip")

    def _run_script(self, work, experiment):
        env = {
            **os.environ,
            "PYTHONPATH": str(self.root / "src"),
            "MPLCONFIGDIR": str(self.cache / "matplotlib"),
        }
        if experiment.reports_progress:
            progress = work / "live-progress.json"
            env["PBS_PORTAL_PROGRESS_FILE"] = str(progress)
            with self.lock:
                self.progress_files[experiment.id] = progress
        env.setdefault("MPLBACKEND", "Agg")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        script = work / "experiments" / f"{experiment.script}.py"
        command = [sys.executable, str(script), *experiment.args]
        with self.lock:
            if self.closing:
                raise RuntimeError("The server is shutting down.")
            process = subprocess.Popen(
                command,
                cwd=self.root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.children.add(process)
        try:
            output, _ = process.communicate(timeout=self.timeout)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command, output=output)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        finally:
            with self.lock:
                self.children.discard(process)

    def close(self):
        with self.lock:
            self.closing = True
            for child in self.children:
                child.kill()
        self.pool.shutdown(cancel_futures=True)


RUNS = ExperimentRuns()
