"""Replace demo risk assessors here; each factory must create a fresh instance.

Custom assessors implement RiskAssessor.bind/assess. Use AssessorBundle.label
for their displayed name. Optional predictor captures the actual forecast; omit
it if the new assessor does not expose a trajectory (the overlay stays empty).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from pbs.prediction.neural import NeuralPredictor
from pbs.risk.assessors import PredictiveAssessor, RiskAssessor
from pbs.systems import SYSTEMS

_NEURAL_SYSTEMS = {
    "nn_traj": lambda: PredictiveAssessor(NeuralPredictor(use_lane=False), name="nn_traj"),
    "nn": lambda: PredictiveAssessor(NeuralPredictor(use_lane=True), name="nn"),
    "nn_ua": lambda: PredictiveAssessor(
        NeuralPredictor(use_lane=True), uncertainty_scale=1.0, name="nn_ua"
    ),
}


def demo_system_factories():
    factories = SYSTEMS.copy()
    for name, factory in _NEURAL_SYSTEMS.items():
        factories.setdefault(name, factory)
    return factories


class RecordedPredictor:
    """Delegate the assessor's single inference and retain the returned forecast."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def predict(self, history, horizon, dt):
        self.latest = self.inner.predict(history, horizon, dt)
        return self.latest


class RecordingAssessor(RiskAssessor):
    """Record exactly what the wrapped assessor saw and returned, without extra inference."""

    def __init__(self, inner, predictor=None):
        self.inner, self.predictor = inner, predictor
        self.frames = []

    def bind(self, scenario):
        self.frames.clear()
        self.inner.bind(scenario)

    def assess(self, ctx, history):
        estimate = self.inner.assess(ctx, history)
        std = getattr(self.predictor, "latest_std", None)
        if std is not None:
            std = np.asarray(std, dtype=float)
            if (
                std.shape != self.predictor.latest.shape
                or not np.isfinite(std).all()
                or np.any(std < 0)
            ):
                raise ValueError("Forecast standard deviations must be finite nonnegative (H, 2).")
        self.frames.append(
            {
                "t": float(ctx.t_now),
                "agent_id": history.agent_id,
                "observed": {
                    "t": history.t.tolist(),
                    "x": history.x.tolist(),
                    "y": history.y.tolist(),
                },
                "predicted": self.predictor.latest.tolist() if self.predictor else [],
                "predicted_std": std.tolist() if std is not None else None,
                "considered": bool(estimate.considered),
                "ttc": float(estimate.ttc) if np.isfinite(estimate.ttc) else None,
                "ego_heading": float(ctx.ego_heading),
            }
        )
        return estimate


class ForecastTrace(Protocol):
    latest: np.ndarray


@dataclass
class AssessorBundle:
    assessor: RiskAssessor
    label: str
    predictor: ForecastTrace | None = None


def make_demo_assessor(name: str) -> AssessorBundle:
    factory = demo_system_factories().get(name)
    if factory is None:
        raise ValueError(f"Unknown demo system: {name}")
    assessor = factory()
    predictor = getattr(assessor, "predictor", None)
    if predictor is not None:
        assessor.predictor = predictor = RecordedPredictor(predictor)
    return AssessorBundle(assessor, system_label(name), predictor)


def system_label(name):
    return {
        "reactive": "Reactive",
        "cv": "Predictive · CV",
        "oracle": "Oracle",
        "nn_traj": "NN-Traj",
        "nn": "NN-Lane",
        "nn_ua": "NN-UA",
    }.get(name, name.upper())


AssessorFactory = Callable[[str], AssessorBundle]
