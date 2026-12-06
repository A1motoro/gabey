"""Replace demo risk assessors here; each factory must create a fresh instance.

Custom assessors implement RiskAssessor.bind/assess. Use AssessorBundle.label
for their displayed name. Optional predictor captures the actual forecast; omit
it if the new assessor does not expose a trajectory (the overlay stays empty).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from pbs.demo.model import ensemble_weights, lidar_weights, waymo_weights
from pbs.prediction.ensemble import EnsemblePredictor
from pbs.prediction.neural import NeuralPredictor
from pbs.risk.assessors import PredictiveAssessor, RiskAssessor, uncertainty_padding
from pbs.risk.ttc import forecast_headings
from pbs.systems import SYSTEMS

_NEURAL_SYSTEMS = {
    "nn_traj": lambda: PredictiveAssessor(NeuralPredictor(use_lane=False), name="nn_traj"),
    "nn": lambda: PredictiveAssessor(NeuralPredictor(use_lane=True), name="nn"),
    "nn_ua": lambda: PredictiveAssessor(
        NeuralPredictor(use_lane=True), uncertainty_scale=1.0, name="nn_ua"
    ),
}


def _waymo_systems():
    """The recorded 1M-window Waymo checkpoint; offered only when its weights exist."""
    path = waymo_weights()
    if path is None:
        return {}

    def predictor():
        return NeuralPredictor(weights_path=path, use_lane=True, name="nn_waymo")

    return {
        "nn_waymo": lambda: PredictiveAssessor(predictor(), name="nn_waymo"),
        "nn_waymo_ua": lambda: PredictiveAssessor(
            predictor(), uncertainty_scale=1.0, name="nn_waymo_ua"
        ),
    }


def _lidar_systems():
    """Plan 3 final checkpoint: trained on LiDAR tracks (highD + simulator + WOMD)."""
    path = lidar_weights()
    if path is None:
        return {}

    def predictor():
        return NeuralPredictor(weights_path=path, use_lane=True, name="nn_lidar")

    return {
        "nn_lidar": lambda: PredictiveAssessor(predictor(), name="nn_lidar"),
        # k = 0.5 is the operating point selected in docs/plan3_lidar_nn_validation.md.
        "nn_lidar_ua": lambda: PredictiveAssessor(
            predictor(), uncertainty_scale=0.5, name="nn_lidar_ua"
        ),
    }


def _ensemble_systems():
    """Accepted Plan 3 merged ensemble; NN-UA pads with member disagreement (kappa = 1)."""
    path = ensemble_weights()
    if path is None:
        return {}

    def predictor():
        return EnsemblePredictor(path, use_lane=True, name="ensemble")

    return {
        "ensemble": lambda: PredictiveAssessor(predictor(), name="ensemble"),
        "ensemble_ua": lambda: PredictiveAssessor(
            predictor(),
            uncertainty_scale=1.0,
            uncertainty_component="epistemic",
            name="ensemble_ua",
        ),
    }


def demo_system_factories():
    factories = SYSTEMS.copy()
    for name, factory in {
        **_NEURAL_SYSTEMS,
        **_waymo_systems(),
        **_lidar_systems(),
        **_ensemble_systems(),
    }.items():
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
        boxes = []
        scale = getattr(self.inner, "uncertainty_scale", 0.0)
        if std is not None and scale > 0 and history.agent_type == "vehicle" and ctx.r_safe is None:
            points = self.predictor.latest
            origin = [history.x[-1], history.y[-1]]
            headings = forecast_headings(points, origin, history.heading[-1])
            # Demo scenes sample at 10 Hz. Show the discrete TTC footprints at whole seconds.
            stride = round(1 / ctx.dt)
            for i in range(stride - 1, len(points), stride):
                length_pad, width_pad = uncertainty_padding(std[i], scale)
                boxes.append(
                    {
                        "step": i + 1,
                        "heading": float(headings[i]),
                        "length": float(ctx.vehicle_length + length_pad),
                        "width": float(ctx.vehicle_width + width_pad),
                    }
                )
        self.frames.append(
            {
                "t": float(ctx.t_now),
                "agent_id": history.agent_id,
                "observed": {
                    "t": history.t.tolist(),
                    "x": history.x.tolist(),
                    "y": history.y.tolist(),
                    "heading_last": float(history.heading[-1]),
                },
                "predicted": self.predictor.latest.tolist() if self.predictor else [],
                "predicted_std": std.tolist() if std is not None else None,
                "forecast_boxes": boxes,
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
        "nn_waymo": "NN-Waymo",
        "nn_waymo_ua": "NN-Waymo-UA",
        "nn_lidar": "NN-LiDAR",
        "nn_lidar_ua": "NN-LiDAR-UA",
        "ensemble": "NN Ensemble",
        "ensemble_ua": "NN Ensemble-UA",
    }.get(name, name.upper())


AssessorFactory = Callable[[str], AssessorBundle]
