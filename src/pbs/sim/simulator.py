"""M3 — closed-loop simulation. Owner: C.

Per step (dt = 0.1 s): observe (with latency) → ego rollout → assess each agent → min TTC
→ decide → update. Receding horizon: every step re-assesses; nothing is cached.
Ego is simulated (reacts to braking); agents are log-replayed (do not react).
"""

from collections import deque
from inspect import signature

import numpy as np

from pbs.perception import LidarBody, PerceptionPipeline
from pbs.risk.assessors import RiskAssessor
from pbs.sim.collision import (
    PEDESTRIAN_RADIUS,
    VEHICLE_LENGTH,
    VEHICLE_WIDTH,
    in_collision,
    swept_contact_fraction,
    swept_min_distance,
)
from pbs.sim.failsafe import FrameFailsafeCoordinator
from pbs.sim.observation import ObservationModel
from pbs.sim.policy import (
    BRAKE,
    COAST_ZERO,
    CRUISE,
    HARD_BRAKE,
    RECOVER,
    SOFT_BRAKE,
    StagedBrakingPolicy,
)
from pbs.sim.timing import ComputationDelayModel
from pbs.types import RiskContext, Scenario, SimLog
from pbs.utils import _cum_arclength, history_until, path_heading, path_point, state_at

DEFAULT_A_BRAKE = 6.0  # m/s²


class MissingObservationError(ValueError):
    """Invalid experiment input, not evidence that the road is empty."""


def advance_motion(v: float, a_brake: float, dt: float, action: str) -> tuple[float, float]:
    """Return travelled arc length and next speed, including stopping within dt."""
    return advance_kinematics(v, 0.0 if action == CRUISE else -a_brake, dt)


def advance_kinematics(
    v: float, a: float, dt: float | np.ndarray
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Displacement and speed at one or more offsets, holding position after stopping."""
    h = np.minimum(dt, v / -a) if a < 0 else dt
    return v * h + 0.5 * a * h * h, np.maximum(0.0, v + a * h)


def _validate(
    scenario, duration, horizon, r_safe, latency, collision_dt, a_brake, *, allow_missing=False
):
    """Reject inputs that would otherwise silently clamp paths or replay endpoints."""
    dt = scenario.dt
    values = (dt, duration, latency, collision_dt, a_brake, scenario.lane_width)
    if not np.all(np.isfinite(values)):
        raise ValueError("Simulation parameters must be finite.")
    if min(dt, collision_dt, a_brake, scenario.lane_width) <= 0:
        raise ValueError("dt, collision_dt, a_brake and lane_width must be positive.")
    if r_safe is not None and (not np.isfinite(r_safe) or r_safe <= 0):
        raise ValueError("r_safe must be finite and positive in legacy circle mode.")
    if duration < 0 or latency < 0:
        raise ValueError("duration and latency must be nonnegative.")
    if not isinstance(horizon, int | np.integer) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer number of steps.")
    steps = int(round(duration / dt))
    if not np.isclose(steps * dt, duration, rtol=0, atol=1e-9):
        raise ValueError("duration must be an integer multiple of scenario.dt.")
    path = np.asarray(scenario.ego_path, dtype=float)
    start = np.asarray(scenario.ego_start, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise ValueError("ego_path must have shape (M, 2), M >= 2.")
    if start.shape != (4,) or not np.all(np.isfinite(start)) or start[3] < 0:
        raise ValueError("ego_start must be finite (x, y, heading, nonnegative speed).")
    if not np.all(np.isfinite(path)) or np.any(np.linalg.norm(np.diff(path, axis=0), axis=1) == 0):
        raise ValueError("ego_path must be finite and have no zero-length segments.")
    if not np.allclose(start[:2], path[0], rtol=0, atol=1e-8):
        raise ValueError("ego_start position must match ego_path[0].")
    cum = _cum_arclength(path)
    angle = start[2] - path_heading(path, 0, cum=cum)
    heading_error = np.arctan2(np.sin(angle), np.cos(angle))
    if abs(heading_error) > 1e-6:
        raise ValueError("ego_start heading must match the first path segment.")
    ids = set()
    for agent in scenario.agents:
        arrays = [np.asarray(getattr(agent, key)) for key in ("t", "x", "y", "v", "heading")]
        if any(a.ndim != 1 or not len(a) or not np.all(np.isfinite(a)) for a in arrays):
            raise ValueError(f"Agent {agent.agent_id!r}: require nonempty finite 1-D arrays.")
        if len({len(a) for a in arrays}) != 1 or np.any(np.diff(agent.t) <= 0):
            raise ValueError(
                f"Agent {agent.agent_id!r}: lengths must match and time must increase."
            )
        if not agent.agent_id or agent.agent_id in ids:
            raise ValueError("Each agent must have a unique nonempty agent_id.")
        ids.add(agent.agent_id)
        earliest_truth = 0.0 if allow_missing else -latency
        if agent.t[0] > earliest_truth + 1e-9:
            raise MissingObservationError(
                f"Agent {agent.agent_id!r}: provide history at or before {earliest_truth:g} s."
            )
        if agent.t[-1] < duration - 1e-9:
            raise ValueError(f"Agent {agent.agent_id!r}: truth must cover duration={duration}.")
    return steps, path, cum


def ego_rollout(
    path: np.ndarray, s: float, v: float, horizon: int, dt: float, *, cum=None
) -> np.ndarray:
    """Ego future under 'keep current speed' along path. (horizon, 2)."""
    if cum is None:
        cum = _cum_arclength(path)
    if s + v * horizon * dt > cum[-1] + 1e-8:
        raise ValueError("ego_path is too short for the requested ego prediction horizon.")
    return path_point(path, s + v * dt * np.arange(1, horizon + 1), cum=cum)


def run_sim(
    scenario: Scenario,
    assessor: RiskAssessor,
    policy,
    duration: float = 10.0,
    horizon: int = 30,
    r_safe: float | None = None,
    latency: float = 0.0,
    collision_dt: float = 0.01,
    *,
    observation_model: ObservationModel | None = None,
    computation_delay_model: ComputationDelayModel | None = None,
    vehicle_length: float = VEHICLE_LENGTH,
    vehicle_width: float = VEHICLE_WIDTH,
    failsafe_coordinator: FrameFailsafeCoordinator | None = None,
    perception_model: PerceptionPipeline | None = None,
) -> SimLog:
    """Run one independent experiment using A's Scenario and P's RiskAssessor.

    With a failsafe coordinator its two channels supply risk and a staged policy
    executes the decision. An observation model can return None or a causal subset
    of the original samples to inject loss. Without T6, missing prehistory raises
    MissingObservationError and observation timestamps must be preserved.
    The assessor must align delayed observations to ctx.t_now + (k+1)*dt.
    State rows include the terminal time. Only action[:executed_steps] is applied.
    Collision sweeps use <= collision_dt linear subintervals (an approximation
    for acceleration), also split at stopping times, path corners and truth knots.
    A collision is recorded permanently; this model does not simulate impacts.
    Optional perception scans from the actual closed-loop ego pose, starting at
    t=0. Its histories use sensor-created IDs; unseen targets are not assessed.
    latency delays stored scans (including their original ego viewpoint), rather
    than rendering old truth from the current pose. Truth collision checks remain
    independent of detection. Oracle cannot consume these unlabelled tracks.
    """
    try:
        return _run_sim(
            scenario,
            assessor,
            policy,
            duration,
            horizon,
            r_safe,
            latency,
            collision_dt,
            observation_model,
            computation_delay_model,
            vehicle_length,
            vehicle_width,
            failsafe_coordinator,
            perception_model,
        )
    finally:
        if failsafe_coordinator is not None:
            failsafe_coordinator.close()


def _run_sim(
    scenario,
    assessor,
    policy,
    duration,
    horizon,
    r_safe,
    latency,
    collision_dt,
    observation_model,
    computation_delay_model,
    vehicle_length,
    vehicle_width,
    failsafe_coordinator,
    perception_model,
):
    if perception_model is not None and observation_model is not None:
        raise ValueError("Choose either perception_model or observation_model, not both.")
    if perception_model is not None and failsafe_coordinator is not None:
        raise ValueError("LiDAR tracks cannot use the truth-ID-based T6 failsafe coordinator.")
    if (
        perception_model is not None
        and getattr(getattr(assessor, "predictor", None), "name", "") == "oracle"
    ):
        raise ValueError(
            "Oracle requires truth agent IDs and cannot assess unlabelled LiDAR tracks."
        )
    dt = scenario.dt
    a_brake = getattr(policy, "a_brake", DEFAULT_A_BRAKE)
    if not all(np.isfinite(d) and d > 0 for d in (vehicle_length, vehicle_width)):
        raise ValueError("Vehicle dimensions must be finite and positive.")
    dimensions = dict(vehicle_length=vehicle_length, vehicle_width=vehicle_width)
    steps, path, path_distances = _validate(
        scenario,
        duration,
        horizon,
        r_safe,
        latency,
        collision_dt,
        a_brake,
        allow_missing=failsafe_coordinator is not None or perception_model is not None,
    )
    scan_queue = deque()
    if perception_model is not None:
        perception_model.reset()
    n = steps + 1
    t = np.arange(n) * dt
    decide_accel = getattr(policy, "decide_accel", None)
    reset = getattr(policy, "reset", None)
    if callable(reset):
        if callable(decide_accel) and "v_target" in signature(reset).parameters:
            reset(v_target=float(scenario.ego_start[3]))
        else:
            reset()
    if failsafe_coordinator is None:
        assessor.bind(scenario)
    else:
        if not isinstance(policy, StagedBrakingPolicy):
            raise ValueError("T6 requires a StagedBrakingPolicy.")
        failsafe_coordinator.bind(
            scenario,
            policy=policy,
            base_latency=failsafe_coordinator.config.base_latency or latency,
        )
    decisions = [] if failsafe_coordinator is not None else None

    path_delta = np.diff(path, axis=0)
    path_angles = np.arctan2(path_delta[:, 1], path_delta[:, 0])
    agent_angles = {a.agent_id: np.unwrap(a.heading) for a in scenario.agents}
    diagonal = np.hypot(vehicle_length, vehicle_width)
    broad_limit = r_safe if r_safe is not None else max(diagonal, diagonal / 2 + PEDESTRIAN_RADIUS)

    def headings_at(arcs):
        indices = np.searchsorted(path_distances, arcs, side="right") - 1
        return path_angles[np.clip(indices, 0, len(path_angles) - 1)]

    ego_x, ego_y, ego_v, ego_a = (np.zeros(n) for _ in range(4))
    ttc = np.full(n, np.inf)
    action: list[str] = []

    s, v = 0.0, float(scenario.ego_start[3])  # arc length along ego_path, speed
    min_dist, collision = np.inf, False
    first_collision_t = None
    min_until_contact = np.inf

    for k in range(n):
        if computation_delay_model is not None and k < steps:
            delay = computation_delay_model.delay_seconds(t_now=float(t[k]))
            if (
                isinstance(delay, bool)
                or not isinstance(delay, int | float | np.integer | np.floating)
                or not np.isfinite(delay)
                or delay < 0
            ):
                raise ValueError("Computation delay must be finite and nonnegative seconds.")
            if delay != 0:
                raise NotImplementedError(
                    "Nonzero computation delay needs an execution queue; only zero is supported."
                )
        ego_xy = path_point(path, s, cum=path_distances)
        ego_x[k], ego_y[k], ego_v[k] = ego_xy[0], ego_xy[1], v

        ctx = RiskContext(
            t_now=t[k],
            ego_xy=ego_xy,
            ego_heading=path_heading(path, s, cum=path_distances),
            ego_v=v,
            ego_future=ego_rollout(path, s, v, horizon, dt, cum=path_distances),
            ego_path=scenario.ego_path,
            lane_width=scenario.lane_width,
            horizon=horizon,
            dt=dt,
            r_safe=r_safe,
            **dimensions,
            ego_future_heading=headings_at(s + v * dt * np.arange(1, horizon + 1)),
        )
        histories = {}
        bodies = []
        for agent in scenario.agents:
            true_xy = state_at(agent, t[k])
            min_dist = min(min_dist, float(np.linalg.norm(ego_xy - true_xy)))
            overlap = in_collision(
                ego_xy,
                true_xy,
                r_safe,
                ego_heading=ctx.ego_heading,
                agent_heading=np.interp(t[k], agent.t, agent_angles[agent.agent_id]),
                pedestrian=agent.agent_type == "pedestrian",
                **dimensions,
            )
            collision |= overlap
            if overlap and first_collision_t is None:
                first_collision_t = float(t[k])
            if perception_model is not None:
                bodies.append(
                    LidarBody(
                        center=true_xy,
                        heading=float(np.interp(t[k], agent.t, agent_angles[agent.agent_id])),
                        length=vehicle_length,
                        width=vehicle_width,
                        radius=PEDESTRIAN_RADIUS if agent.agent_type == "pedestrian" else None,
                    )
                )
                continue
            history = history_until(agent, t[k] - latency)
            if not len(history.t):
                if failsafe_coordinator is not None:
                    histories[agent.agent_id] = None
                    continue
                raise MissingObservationError(f"No observable history for {agent.agent_id!r}.")
            if observation_model is not None:
                reference_t = history.t.copy()
                history = observation_model.observe(history, t_now=float(t[k]))
                if failsafe_coordinator is not None:
                    if history is not None and (
                        history.agent_id != agent.agent_id
                        or not np.all(np.isin(history.t, reference_t))
                        or not np.all(np.diff(history.t) > 0)
                    ):
                        raise ValueError(
                            "T6 observation must preserve identity and causal timestamps."
                        )
                elif (
                    history is None
                    or history.agent_id != agent.agent_id
                    or not np.array_equal(history.t, reference_t)
                ):
                    raise ValueError("Observation model must preserve agent ID and timestamps.")
            if failsafe_coordinator is not None:
                histories[agent.agent_id] = history
                continue
            est = assessor.assess(ctx, history)
            if est.considered:
                if np.isnan(est.ttc) or est.ttc < 0:
                    raise ValueError(f"Invalid TTC from assessor for {history.agent_id!r}.")
                ttc[k] = min(ttc[k], est.ttc)

        if perception_model is not None:
            scans = perception_model.observe(
                t_now=float(t[k]),
                ego_xy=ego_xy,
                ego_heading=ctx.ego_heading,
                current_agent_states=bodies,
            )
            scan_queue.append((float(t[k]), scans))
            cutoff = float(t[k] - latency + 1e-9)
            while len(scan_queue) > 1 and scan_queue[1][0] <= cutoff:
                scan_queue.popleft()
            perceived = scan_queue[0][1] if scan_queue[0][0] <= cutoff else []
            for history in perceived:
                est = assessor.assess(ctx, history)
                if est.considered:
                    if np.isnan(est.ttc) or est.ttc < 0:
                        raise ValueError(f"Invalid TTC from assessor for {history.agent_id!r}.")
                    ttc[k] = min(ttc[k], est.ttc)

        if failsafe_coordinator is not None:
            decision = failsafe_coordinator.step_frame(
                k, ctx, histories, current_policy_mode=policy.state
            )
            decisions.append(decision)
            ttc[k] = decision.effective_ttc
        if first_collision_t is None or first_collision_t == t[k]:
            min_until_contact = min(min_until_contact, min_dist)
        if k == steps:
            # Keep equal-length columns without asking policy to execute an extra action.
            action.append(action[-1] if action else CRUISE)
            break
        if callable(decide_accel):
            override = {"mode_override": decision.mode_override} if decisions is not None else {}
            act, a = decide_accel(ttc[k], v=v, dt=dt, **override)
            if act not in (
                CRUISE,
                RECOVER,
                SOFT_BRAKE,
                HARD_BRAKE,
                BRAKE,
                COAST_ZERO,
            ) or not np.isfinite(a):
                raise ValueError(f"Invalid acceleration policy output: {(act, a)!r}.")
        else:
            act = policy.decide(ttc[k])
            if act not in (BRAKE, CRUISE):
                raise ValueError(f"Unknown policy action: {act!r}.")
            a = -a_brake if act == BRAKE and v > 0 else 0.0
        action.append(act)
        ego_a[k] = a
        ds, next_v = advance_kinematics(v, a, dt)
        if s + ds > path_distances[-1] + 1e-8:
            raise ValueError("ego_path ends before the next simulated position.")

        # Sweep true trajectories, not the predictor's output.
        offsets = list(np.linspace(0, dt, int(np.ceil(dt / collision_dt)) + 1))
        if a < 0 and 0 < v / -a < dt:
            offsets.append(v / -a)
        first = np.searchsorted(path_distances, s, side="right")
        last = np.searchsorted(path_distances, s + ds, side="left")
        for distance in path_distances[first:last] - s:
            # Stable positive root of v*h + a*h²/2 = distance, including a=0.
            offsets.append(2 * distance / (v + np.sqrt(max(0, v * v + 2 * a * distance))))
        before_contact = first_collision_t is None
        intervals = []
        for agent in scenario.agents:
            knots = agent.t[(agent.t > t[k]) & (agent.t < t[k + 1])] - t[k]
            times = np.unique(np.concatenate([offsets, knots]))
            arcs = s + advance_kinematics(v, a, times)[0]
            positions = path_point(path, arcs, cum=path_distances)
            truth = [state_at(agent, t[k] + h) for h in times]
            mid = (times[:-1] + times[1:]) / 2
            ego_headings = headings_at(s + advance_kinematics(v, a, mid)[0])
            other_headings = np.interp(t[k] + mid, agent.t, agent_angles[agent.agent_id])
            for j in range(len(times) - 1):
                distance = swept_min_distance(
                    positions[j], positions[j + 1], truth[j], truth[j + 1]
                )
                min_dist = min(min_dist, distance)
                if before_contact:
                    intervals.append(
                        (
                            times[j],
                            times[j + 1],
                            positions[j],
                            positions[j + 1],
                            truth[j],
                            truth[j + 1],
                            distance,
                        )
                    )
                if before_contact and distance <= broad_limit:
                    fraction = swept_contact_fraction(
                        positions[j],
                        positions[j + 1],
                        truth[j],
                        truth[j + 1],
                        r_safe,
                        ego_heading=ego_headings[j],
                        agent_heading=other_headings[j],
                        pedestrian=agent.agent_type == "pedestrian",
                        **dimensions,
                    )
                    if fraction is None:
                        continue
                    collision = True
                    contact = float(t[k] + times[j] + fraction * (times[j + 1] - times[j]))
                    if first_collision_t is None or contact < first_collision_t:
                        first_collision_t = contact
        if before_contact and first_collision_t is not None:
            cutoff = first_collision_t - t[k]
            for start, end, p0, p1, q0, q1, distance in intervals:
                if start >= cutoff:
                    continue
                if end > cutoff:
                    f = (cutoff - start) / (end - start)
                    distance = swept_min_distance(p0, p0 + f * (p1 - p0), q0, q0 + f * (q1 - q0))
                min_until_contact = min(min_until_contact, distance)
        s += ds
        v = next_v

    return SimLog(
        t,
        ego_x,
        ego_y,
        ego_v,
        ego_a,
        action,
        ttc,
        float(min_dist),
        bool(collision),
        executed_steps=steps,
        failsafe_decisions=decisions,
        first_collision_t=first_collision_t,
        min_dist_until_contact=min_until_contact,
    )
