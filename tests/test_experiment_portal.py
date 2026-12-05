"""Live results and fallbacks must keep their provenance and last-good artifacts."""

import json
import time
from zipfile import ZipFile

import pytest

from pbs.demo import portal
from pbs.demo.portal_catalog import EXPERIMENTS, Experiment


@pytest.fixture
def runs(tmp_path):
    service = portal.ExperimentRuns(tmp_path, timeout=2)
    yield service
    service.close()


def finished(runs, experiment):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        status = runs.status(experiment)
        if status["status"] not in {"queued", "running"}:
            return status
        time.sleep(0.02)
    pytest.fail(f"Experiment did not finish: {experiment.id}")


def test_failed_retry_keeps_last_good_run(runs):
    script = runs.root / "experiments" / "trial.py"
    script.parent.mkdir()
    script.write_text(
        "from pathlib import Path\n"
        "root = Path(__file__).resolve().parents[1]\n"
        "(root / 'outputs/logs/run.json').write_text('{\"n\": 2}')\n",
        encoding="utf-8",
    )
    experiment = Experiment("trial", "Trial", "Test", "", "trial", sources=("logs/run.json",))
    runs.start(experiment)
    assert finished(runs, experiment)["source"] == "live"
    assert runs.artifact(experiment, "run.json") == (b'{"n": 2}', "application/json")
    assert not (runs.root / "outputs" / "logs" / "run.json").exists()

    script.write_text("raise RuntimeError('no result')", encoding="utf-8")
    runs.start(experiment)
    status = finished(runs, experiment)
    assert (status["status"], status["source"]) == ("fallback", "cache")
    assert runs.artifact(experiment, "run.json") == (b'{"n": 2}', "application/json")
    assert runs.artifact(experiment, "../run.json") is None


def test_first_failure_uses_only_its_own_snapshot(runs, monkeypatch, tmp_path):
    bundle = tmp_path / "snapshots.zip"
    with ZipFile(bundle, "w") as archive:
        archive.writestr("trial/run.json", '{"sample": true}')
        archive.writestr("another/unrelated.csv", "x\n1\n")
    monkeypatch.setattr(portal, "SNAPSHOTS", bundle)
    experiment = Experiment("trial", "Trial", "Test", "", "missing")
    runs.start(experiment)
    status = finished(runs, experiment)
    assert (status["status"], status["source"]) == ("fallback", "snapshot")
    assert [file["name"] for file in status["files"]] == ["run.json"]
    assert runs.artifact(experiment, "run.json")[0] == b'{"sample": true}'
    assert runs.artifact(experiment, "unrelated.csv") is None


def test_snapshot_bundle_covers_every_runnable_experiment(runs):
    with ZipFile(portal.SNAPSHOTS) as archive:
        assert archive.testzip() is None
    for experiment in EXPERIMENTS.values():
        if experiment.script:
            assert runs._files(experiment, "snapshot"), experiment.id
        else:
            assert runs.start(experiment)["status"] == experiment.availability


def test_running_experiment_reports_real_partial_progress(runs):
    script = runs.root / "experiments" / "trial.py"
    script.parent.mkdir()
    script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        'path = Path(os.environ["PBS_PORTAL_PROGRESS_FILE"])\n'
        'pending = path.with_suffix(".tmp")\n'
        'pending.write_text(\'{"completed": 1, "total": 2}\')\n'
        "pending.replace(path)\n"
        'while not Path("release").exists(): time.sleep(0.01)\n'
        '(Path(__file__).resolve().parents[1] / "outputs/logs/run.json").write_text("{}")\n',
        encoding="utf-8",
    )
    experiment = Experiment(
        "trial",
        "Trial",
        "Test",
        "",
        "trial",
        sources=("logs/run.json",),
        reports_progress=True,
    )
    runs.start(experiment)
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if runs.status(experiment)["progress"] == {"completed": 1, "total": 2}:
            break
        time.sleep(0.01)
    else:
        pytest.fail("No partial progress from the running experiment")
    assert runs.status(experiment, snapshot=True)["progress"] is None
    (runs.root / "release").touch()
    status = finished(runs, experiment)
    assert status["source"] == "live"
    assert status["progress"] is None


def test_cut_in_snapshot_contains_all_nine_measured_cases():
    with ZipFile(portal.SNAPSHOTS) as archive:
        payload = json.loads(archive.read("exp06/live_grid.json"))
    assert payload["completed"] == payload["total"] == sum(payload["counts"].values()) == 40
    assert len(payload["slots"]) == 9
    assert all(case["result"]["systems"].keys() == {"reactive", "cv"} for case in payload["slots"])
