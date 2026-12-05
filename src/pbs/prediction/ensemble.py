"""Opt-in homogeneous ResMLP ensemble; pure NumPy, unchanged Predictor contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from pbs.prediction.neural import NeuralPredictor, _layer_norm, _silu, _softplus


def _integer_metadata(raw, key):
    value = np.asarray(raw.get(key))
    if value.ndim != 0 or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f"{key} must be an integer scalar")
    return int(value)


def decompose_uncertainty(means, stds):
    """Population mixture moments in the common local (longitudinal, lateral) frame.

    Input shape is (members, ..., 2). Variances use 1/M, not the sample 1/(M-1).
    Total uncertainty is never clipped to the single member's sigma_max.
    """
    means, stds = np.asarray(means, dtype=float), np.asarray(stds, dtype=float)
    if means.shape != stds.shape or means.ndim < 3 or means.shape[0] < 1:
        raise ValueError("means/stds must have matching nonempty (M, ..., 2) shapes")
    if means.shape[-1] != 2 or not np.isfinite(means).all():
        raise ValueError("means must be finite with final dimension 2")
    if not np.isfinite(stds).all() or np.any(stds <= 0):
        raise ValueError("member stds must be finite and positive")
    mean = means.mean(axis=0)
    aleatoric_var = np.mean(stds**2, axis=0)
    epistemic_var = np.mean((means - mean) ** 2, axis=0)
    return mean, np.sqrt(aleatoric_var), np.sqrt(epistemic_var)


def pack_ensemble(paths: Sequence[Path], output: Path) -> None:
    """Bundle schema-1 member checkpoints without changing their parameter schema."""
    if not paths:
        raise ValueError("At least one member is required")
    arrays = {"ensemble_schema_version": np.int32(1), "member_count": np.int32(len(paths))}
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as z:
            arrays.update({f"member_{i}__{key}": z[key] for key in z.files})
    # Validate before writing an artifact that downstream consumers might load.
    EnsemblePredictor(arrays)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)


class EnsemblePredictor(NeuralPredictor):
    """Stacked matrix inference with latest_std = sqrt(aleatoric² + epistemic²).

    latest_aleatoric_std and latest_epistemic_std use the same local-frame (H, 2)
    convention as NeuralPredictor.latest_std. Bind/predict and feature extraction
    reuse NeuralPredictor, including its single stationary frame CV fallback.
    """

    def __init__(self, weights_path, *, use_lane=True, name="nn_ensemble"):
        if isinstance(weights_path, Mapping):
            raw = weights_path
        else:
            with np.load(weights_path, allow_pickle=False) as z:
                raw = {k: z[k] for k in z.files}
        if _integer_metadata(raw, "ensemble_schema_version") != 1:
            raise ValueError("Unsupported ensemble schema")
        count = _integer_metadata(raw, "member_count")
        if not 1 <= count <= 100:
            raise ValueError("member_count must be in [1, 100]")
        members = []
        for i in range(count):
            prefix = f"member_{i}__"
            weights = {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}
            members.append(NeuralPredictor(weights=weights, use_lane=use_lane))
        first = members[0]
        signature = (
            "hidden_dim",
            "input_dim",
            "history_steps",
            "model_horizon",
            "model_dt",
            "n_res_blocks",
            "sigma_min",
            "sigma_max",
            "ln_eps",
        )
        if any(any(getattr(m, k) != getattr(first, k) for k in signature) for m in members):
            raise ValueError("Ensemble members must have identical architecture and metadata")
        self.__dict__.update(vars(first))
        self.members = members
        self.member_count = count
        self.name = name
        self.weights_path = None if isinstance(weights_path, Mapping) else Path(weights_path)
        for key in (
            "_in_wt",
            "_in_b",
            "_in_ln_w",
            "_in_ln_b",
            "_mean_wt",
            "_mean_b",
            "_std_wt",
            "_std_b",
        ):
            setattr(self, key, np.stack([getattr(m, key) for m in members]))
        self._stacked_blocks = [
            tuple(np.stack([m._blocks[i][j] for m in members]) for j in range(8))
            for i in range(self.n_res_blocks)
        ]
        self.latest_aleatoric_std = None
        self.latest_epistemic_std = None
        self._member_means = None
        self._member_stds = None

    def bind(self, scenario):
        super().bind(scenario)
        self.latest_aleatoric_std = None
        self.latest_epistemic_std = None
        self._member_means = self._member_stds = None

    def _forward_pretransposed(self, feat, cv_anchor):
        x = np.asarray(feat, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        h = _silu(
            _layer_norm(
                x[None] @ self._in_wt + self._in_b[:, None],
                self._in_ln_w[:, None],
                self._in_ln_b[:, None],
                self.ln_eps,
            )
        )
        for _, w1t, b1, ln_w, ln_b, _, w2t, b2 in self._stacked_blocks:
            z = _silu(_layer_norm(h @ w1t + b1[:, None], ln_w[:, None], ln_b[:, None], self.ln_eps))
            h = h + z @ w2t + b2[:, None]
        shape = (self.member_count, len(x), self.model_horizon, 2)
        means = (h @ self._mean_wt + self._mean_b[:, None]).reshape(shape).astype(float)
        means += np.asarray(cv_anchor)
        logits = (h @ self._std_wt + self._std_b[:, None]).reshape(shape).astype(float)
        stds = np.clip(_softplus(logits) + self.sigma_min, self.sigma_min, self.sigma_max)
        if single:
            means, stds = means[:, 0], stds[:, 0]
        self._member_means, self._member_stds = means, stds
        mean, a, e = decompose_uncertainty(means, stds)
        return mean, np.hypot(a, e)

    def _forward_single(self, feat, cv_anchor):
        return self._forward_pretransposed(feat, cv_anchor)

    def forward_components(self, hist_traj, lane_ctx=None, *, traj_normalized=True):
        """Return local batch (mean, aleatoric_std, epistemic_std), shapes (N, 40, 2)."""
        self.forward_batch(hist_traj, lane_ctx, traj_normalized=traj_normalized)
        return decompose_uncertainty(self._member_means, self._member_stds)

    def _resample_horizon(self, mean_local, std_local, horizon, dt):
        # Resample every member first: interpolation of a mixture std would lose
        # the law-of-total-variance identity when member trajectories cross.
        if horizon <= self.model_horizon and np.isclose(dt, self.model_dt, rtol=1e-6, atol=1e-7):
            mean, a, e = decompose_uncertainty(
                self._member_means[:, :horizon], self._member_stds[:, :horizon]
            )
            self.latest_aleatoric_std, self.latest_epistemic_std = a, e
            return mean, np.hypot(a, e)
        pairs = [
            NeuralPredictor._resample_horizon(self, mu, std, horizon, dt)
            for mu, std in zip(self._member_means, self._member_stds, strict=True)
        ]
        mean, a, e = decompose_uncertainty(
            np.stack([p[0] for p in pairs]),
            np.stack([p[1] for p in pairs]),
        )
        self.latest_aleatoric_std, self.latest_epistemic_std = a, e
        return mean, np.hypot(a, e)

    def predict(self, history, horizon, dt):
        self.latest_aleatoric_std = self.latest_epistemic_std = None
        out = super().predict(history, horizon, dt)
        if self.latest_aleatoric_std is None:
            # Empty horizon or existing stationary-single-frame fallback.
            self.latest_aleatoric_std = self.latest_std.copy()
            self.latest_epistemic_std = np.zeros_like(self.latest_std)
        return out
