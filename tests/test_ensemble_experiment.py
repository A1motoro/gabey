"""Verify experiment adapters actually pass the frozen risk/simulation boundary."""

from experiments.exp10_deep_ensemble import ComponentPredictor, fixtures
from pbs.prediction import EnsemblePredictor
from pbs.risk import PredictiveAssessor
from pbs.sim.policy import StagedBrakingPolicy
from pbs.sim.simulator import run_sim
from tests.test_ensemble import bundle
from tests.test_neural_predictor import make_synthetic_weights


def test_component_adapter_closed_loop():
    p = ComponentPredictor(
        EnsemblePredictor(
            bundle(
                [
                    make_synthetic_weights(80, 16, seed=0),
                    make_synthetic_weights(80, 16, seed=1),
                ]
            )
        ),
        "aleatoric",
        history_frames=2,
    )
    scene = fixtures(quick=True)["normal_cut_in"]
    log = run_sim(
        scene,
        PredictiveAssessor(p, uncertainty_scale=1),
        StagedBrakingPolicy(),
        duration=0.3,
        horizon=40,
    )
    assert log.executed_steps == 3
    assert p.rows
    assert max(r["history_frames"] for r in p.rows) <= 2
