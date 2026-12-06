"""Showcase trained-model slides: evidence card, fixture forecasts and HTTP endpoints."""

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from pbs.demo import model
from pbs.demo.server import DemoHandler, ThreadingHTTPServer, forecast
from pbs.prediction.constant import ConstantVelocityPredictor
from pbs.utils import history_until


def test_model_card_reads_recorded_evidence():
    card = model.model_card()
    json.dumps(card, allow_nan=False)
    assert card["checkpoints"]["nn"]["hidden_dim"] == 256
    if model.waymo_weights() is None:
        pytest.skip("Waymo artifact not present")
    sizes = [row["n_train"] for row in card["waymo"]["scaling"]]
    assert sizes == [1000, 10000, 100000, 1000000]
    assert card["waymo"]["scaling"][-1]["val_ade_4s"]["mean"] == pytest.approx(1.181, abs=5e-4)


def test_forecasts_are_the_predictors_actual_outputs():
    result = model.open_loop_forecasts("synthetic")
    json.dumps(result, allow_nan=False)
    scenario, _, _ = model.load_forecast_scene("synthetic")
    step = result["agents"][0]["steps"][15]
    expected = ConstantVelocityPredictor().predict(
        history_until(scenario.agents[0], step["t"]), 30, 0.1
    )
    np.testing.assert_allclose(step["models"]["cv"]["mean"], expected, atol=1e-3)
    errors = step["models"]["cv"]["errors"]
    assert step["models"]["cv"]["ade"] == pytest.approx(np.mean(errors), abs=2e-3)


def test_waymo_fixture_truth_stops_at_the_recording():
    scene = next(key for key in model.forecast_scenes() if key.startswith("waymo:"))
    scenario, _, _ = model.load_forecast_scene(scene)
    end = scenario.agents[0].t[-1]
    for step in model.open_loop_forecasts(scene)["agents"][0]["steps"]:
        assert len(step["truth"]) == min(30, int(round((end - step["t"]) / 0.1)))


def test_fixture_summary_covers_every_waymo_cut_in():
    summary = model.fixture_summary()
    waymo = [key for key in model.forecast_scenes() if key.startswith("waymo:")]
    assert [clip["scene_id"] for clip in summary["clips"]] == waymo
    assert sum(summary["wins"].values()) == len(waymo)


def test_forecast_rejects_unknown_input():
    for bad in ({"scene_id": "nowhere"}, {"scene_id": "synthetic", "gap_d": 3}, []):
        with pytest.raises(ValueError):
            forecast(bad)


def test_http_model_and_forecast_endpoints():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
    except PermissionError:
        pytest.skip("Local socket binding is disabled in this sandbox.")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        for path in ("/portal-model.js", "/portal-road.js", "/showcase"):
            with urlopen(base + path) as response:
                assert response.status == 200
        with urlopen(base + "/api/model") as response:
            card = json.load(response)
        assert "synthetic" in card["scenes"]
        with urlopen(Request(base + "/api/forecast", data=b'{"scene_id":"synthetic"}')) as response:
            assert json.load(response)["agents"][0]["steps"]
        with pytest.raises(HTTPError) as exc:
            urlopen(Request(base + "/api/forecast", data=b'{"scene_id":"nowhere"}'))
        assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_showcase_data_shape():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "src/pbs/demo/showcase_data.json"
    data = json.loads(path.read_text())
    assert len(data["exp06"]["rows"]) == sum(data["exp06"]["counts"].values())
    assert {row["system"] for row in data["exp02"]["tradeoff"]} >= {"reactive", "cv"}
    for system in data["exp03"]["systems"]:
        for threshold in data["exp03"]["thresholds"]:
            outcomes = {cell[2] for cell in data["exp03"]["cells"][f"{system}|{threshold}"]}
            assert outcomes <= {"benign", "avoided", "collision", "late"}
    assert len(data["cv_horizon"]["models"]["cv"]["mean"]) == len(data["cv_horizon"]["lookahead"])
    assert set(data["exp05"]["lead"]) == set(data["exp05"]["systems"])


def test_showcase_assets_are_served():
    from pbs.demo.server import ASSETS

    assert "/portal-showcase.js" in ASSETS


def test_final_lidar_predictor_is_offered():
    from pbs.demo.assessors import demo_system_factories
    from pbs.demo.model import forecast_models, model_card

    assert "nn_lidar" in forecast_models()
    assert {"nn_lidar", "nn_lidar_ua"} <= set(demo_system_factories())
    card = model_card()
    assert card["checkpoints"]["nn_lidar"]["n_train"] > 100_000
    assert card["lidar"]["frozen_waymo_12_clips_open_loop_ade_2s"]["run4_highd_sim_womd_n00"] < 0.6


def test_final_ensemble_is_the_showcase_model():
    from pbs.demo.assessors import demo_system_factories
    from pbs.demo.model import forecast_models, model_card, open_loop_forecasts

    assert "ensemble" in forecast_models()
    assert {"ensemble", "ensemble_ua"} <= set(demo_system_factories())
    card = model_card()["ensemble"]
    assert card["acceptance"]["accepted"] is True
    assert [r["label"] for r in card["rounds"]] == ["50/50", "60/40", "75/25"]
    assert any(r["variant"] == "merged_k10" for r in card["stress"])
    step = open_loop_forecasts("synthetic")["agents"][0]["steps"][10]["models"]["ensemble"]
    assert len(step["std_epistemic"]) == len(step["std"])
