"""Compute once in Python; present the actual decisions in any renderer."""

from dataclasses import replace

import numpy as np

from pbs.demo.assessors import (
    AssessorFactory,
    RecordingAssessor,
    demo_system_factories,
    make_demo_assessor,
    system_label,
)
from pbs.demo.follower import follower_config, follower_replay
from pbs.demo.perception import reference_scans, scan_payload
from pbs.demo.scene import (
    DEFAULTS,
    PERCEPTION_CASES,
    PRESETS,
    RANGES,
    PerceptionSceneAdapter,
    SceneAdapter,
    SyntheticCutInAdapter,
    WaymoJsonAdapter,
    waymo_catalog,
)
from pbs.eval.counterfactual import is_benign
from pbs.eval.metrics import brake_activity, evaluate
from pbs.perception import PerceptionPipeline
from pbs.sim.collision import VEHICLE_LENGTH, VEHICLE_WIDTH
from pbs.sim.observation import GaussianObservationModel
from pbs.sim.policy import HysteresisPolicy, StagedBrakingPolicy, is_braking_action
from pbs.sim.simulator import run_sim
from pbs.utils import path_heading, state_at

DURATION = 10.0
HORIZON = 30


NOISE_LEVELS = {
    "none": None,
    "low": dict(pos_std=0.10, heading_std=0.02, speed_std=0.15),
    "medium": dict(pos_std=0.25, heading_std=0.05, speed_std=0.40),
}
OPTIONS = dict(
    left_system="reactive",
    right_system="cv",
    scene_id="synthetic",
    policy="hysteresis",
    noise_level="none",
    vehicle_width=VEHICLE_WIDTH,
)


def get_config():
    return {
        "defaults": DEFAULTS,
        "systems": {key: system_label(key) for key in demo_system_factories()},
        "scenes": {
            "synthetic": "Synthetic cut-in",
            **{key: label for key, (label, _) in PERCEPTION_CASES.items()},
            **{key: "Waymo · " + clip["label"] for key, clip in waymo_catalog().items()},
        },
        "perception_scenes": list(PERCEPTION_CASES),
        "ui_defaults": {
            **OPTIONS, "vehicle_width": 2.0, "policy": "staged", "right_system": "nn_ua"
        },
        "ranges": RANGES,
        "presets": PRESETS,
        "fixed": {
            "v_ego": 15,
            "duration": DURATION,
            "dt": 0.1,
            "horizon_s": 3,
            "ttc_threshold": 2,
            "policy": "hysteresis",
            "t_on": 2.0,
            "t_off": 3.0,
            "a_brake": 6,
            "vehicle_length_m": VEHICLE_LENGTH,
            "vehicle_width_m": VEHICLE_WIDTH,
        },
    }


def _track(traj):
    return {
        "agent_id": traj.agent_id,
        "t": traj.t.tolist(),
        "x": traj.x.tolist(),
        "y": traj.y.tolist(),
        "heading": traj.heading.tolist(),
        "v": traj.v.tolist(),
    }


def simulate(
    config,
    *,
    adapter: SceneAdapter | None = None,
    observation_factory=None,
    computation_delay_factory=None,
    latency=0.0,
    assessor_factory: AssessorFactory = make_demo_assessor,
):
    """A fresh observation model per side; seeded models can supply matched noise.

    Each side receives independent observation and timing models from factories.
    Only zero computation delay is supported; nonzero requests fail explicitly.
    """
    if not isinstance(config, dict):
        raise ValueError("Parameters must be a JSON object.")
    options = {key: config.get(key, default) for key, default in OPTIONS.items()}
    catalog = get_config()
    choices = {
        "left_system": catalog["systems"],
        "right_system": catalog["systems"],
        "policy": ("hysteresis", "staged"),
        "noise_level": NOISE_LEVELS,
        "scene_id": catalog["scenes"],
        "vehicle_width": (2.0, 2.5),
    }
    for key, allowed in choices.items():
        if not isinstance(options[key], str | float | int) or options[key] not in allowed:
            raise ValueError(f"Unknown {key}: {options[key]}")
    follower = follower_config(config.get("follower"))
    panel_mode = "left_input" in config or "right_input" in config
    inputs = [config.get(side + "_input", "trajectory") for side in ("left", "right")]
    for source, name in zip(inputs, [options["left_system"], options["right_system"]], strict=True):
        if source not in ("trajectory", "lidar"):
            raise ValueError("Input must be trajectory or lidar.")
        if source == "lidar" and name == "oracle":
            raise ValueError("Oracle requires original trajectory IDs.")
    params = {
        key: value for key, value in config.items()
        if key not in OPTIONS and key not in ("follower", "left_input", "right_input")
    }
    scene_id = options["scene_id"]
    if adapter is None:
        if scene_id in PERCEPTION_CASES:
            adapter = PerceptionSceneAdapter(scene_id)
        elif scene_id == "synthetic":
            adapter = SyntheticCutInAdapter()
        else:
            adapter = WaymoJsonAdapter(scene_id)
        if scene_id != "synthetic" and params:
            raise ValueError("Synthetic parameters only apply to the synthetic scene.")
    scene = adapter.load(params)
    systems = [options["left_system"], options["right_system"]]
    policy = StagedBrakingPolicy if options["policy"] == "staged" else HysteresisPolicy
    noise = NOISE_LEVELS[options["noise_level"]]
    duration = scene.duration
    if "oracle" in systems and scene.scenario.agents:
        # Match both panels' end times and reserve a complete future for the last Oracle call.
        last_truth = min(a.t[-1] for a in scene.scenario.agents)
        dt = scene.scenario.dt
        duration = min(duration, round(np.floor((last_truth + 1e-8) / dt) - HORIZON) * dt)
        if duration <= 0:
            raise ValueError("Insufficient recorded future for this Oracle comparison.")
    scenario = scene.scenario
    if not np.isclose(scenario.dt, 0.1):
        raise ValueError("Demo adapters must resample to dt=0.1 s.")
    benign = bool(is_benign(scenario, duration=duration, vehicle_width=options["vehicle_width"]))
    output_key = "panels" if panel_mode else "systems"
    result = {
        "version": 2 if panel_mode else 1,
        "params": scenario.params,
        "comparison": systems,
        "fixed": {
            **catalog["fixed"],
            "policy": options["policy"],
            "noise_level": options["noise_level"],
            "vehicle_width_m": options["vehicle_width"],
            "duration": duration,
            "v_ego": scenario.ego_start[3],
            "scene_duration": scene.duration,
        },
        "source": scene.source,
        "road_lines": (
            [np.asarray(line).tolist() for line in scene.road_lines]
            if scene.road_lines is not None
            else None
        ),
        "ego_path": scenario.ego_path.tolist(),
        "lane_width": scenario.lane_width,
        "ego_reference": _track(scene.ego_reference) if scene.ego_reference else None,
        "agents": [_track(a) for a in scenario.agents],
        output_key: {},
    }
    if follower is not None:
        result["fixed"]["follower"] = {
            "init_rear_gap": follower.init_rear_gap, "reaction_time": follower.reaction_time
        }
    for side, name, source in zip(("left", "right"), systems, inputs, strict=True):
        key = side if panel_mode else name
        if key in result[output_key]:
            continue
        bundle = assessor_factory(name)
        recorder = RecordingAssessor(bundle.assessor, bundle.predictor)
        model = observation_factory() if observation_factory and source == "trajectory" else None
        if source == "trajectory" and model is None and noise is not None:
            model = GaussianObservationModel(seed=0, **noise)
        timing = computation_delay_factory() if computation_delay_factory else None
        controller = policy()
        if isinstance(controller, StagedBrakingPolicy):
            result["fixed"].update(
                jerk_soft=controller.jerk_soft,
                jerk_hard=controller.jerk_hard,
                t_on_soft=controller.t_on_soft,
                t_on_hard=controller.t_on_hard,
                t_off_soft=controller.t_off_soft,
                t_off_hard=controller.t_off_hard,
            )
        pipeline = PerceptionPipeline(record_frames=True) if source == "lidar" else None
        log = run_sim(
            scenario,
            recorder,
            controller,
            vehicle_width=options["vehicle_width"],
            duration=duration,
            horizon=HORIZON,
            observation_model=model,
            perception_model=pipeline,
            latency=latency,
            computation_delay_model=timing,
        )
        result["t"] = log.t.tolist()
        # Retain per-agent traces so adding a dataset with multiple agents needs no schema change.
        distances = [
            min(
                (float(np.linalg.norm(np.array([x, y]) - state_at(a, t))) for a in scenario.agents),
                default=None,
            )
            for t, x, y in zip(log.t, log.ego_x, log.ego_y, strict=True)
        ]
        headings = [path_heading(scenario.ego_path, 0)] * len(log.t)
        for frame in recorder.frames:
            headings[int(round(frame["t"] / scenario.dt))] = frame["ego_heading"]
        scan_data = {}
        if panel_mode:
            if pipeline is None:
                scans = reference_scans(scenario, log, headings, options["vehicle_width"])
            else:
                scans = pipeline.frames
                headings = [frame.ego_heading for frame in scans]
            scan_data = {"input": source, "scans": [scan_payload(frame) for frame in scans]}
        # M4's legacy metric entry points expect binary command labels.
        metric_log = replace(
            log, action=["brake" if is_braking_action(a) else "cruise" for a in log.action]
        )
        activity = brake_activity(metric_log)
        rear = follower_replay(log, follower, scene) if follower is not None else None
        contact = rear["contact_t"] if rear is not None else log.first_collision_t
        until = duration if contact is None else contact
        applied = (np.arange(len(log.t)) < log.executed_steps) & (log.t < until - 1e-9)
        # A running maximum freezes at contact and ignores the terminal display row.
        decel = np.maximum.accumulate(np.where(applied, np.maximum(-log.ego_a, 0), 0.0))
        jerk_steps = np.abs(np.diff(log.ego_a, prepend=0.0)) / scenario.dt
        jerk = np.maximum.accumulate(np.where(applied, jerk_steps, 0.0))
        summary = {
            **evaluate(metric_log, benign),
            "max_decel": float(decel[-1]),
            "peak_jerk": float(jerk[-1]),
            "brake_count": activity["total_count"],
            "brake_duration_s": activity["total_duration_s"],
            "metrics_until_t": float(log.t[-1]),
        }
        if contact is not None:
            # Stop presentation statistics at contact, not after the unmodelled impact.
            clipped = []
            for episode in activity["episodes"]:
                if episode["start_t"] >= contact - 1e-9:
                    continue
                finish = min(episode["end_t"], contact)
                released = episode["release_t"]
                clipped.append(
                    {
                        **episode,
                        "end_t": finish,
                        "release_t": (
                            released if released is not None and released < contact else None
                        ),
                        "duration_s": finish - episode["start_t"],
                    }
                )
            activity["episodes"] = clipped
            activity["total_count"] = len(clipped)
            activity["total_duration_s"] = sum(e["duration_s"] for e in clipped)
            for i, t in enumerate(log.t):
                if t >= contact:
                    activity["count"][i] = len(clipped)
                    activity["duration_s"][i] = activity["total_duration_s"]
            minimum = log.min_dist_until_contact
            if contact != log.first_collision_t:
                # Include the front separation at the fractional rear-contact time.
                ego = [np.interp(contact, log.t, col) for col in (log.ego_x, log.ego_y)]
                at_contact = [np.linalg.norm(ego - state_at(a, contact)) for a in scenario.agents]
                before = [
                    d for d, t in zip(distances, log.t, strict=True)
                    if t < contact and d is not None
                ]
                minimum = min(before + at_contact, default=None)
            summary.update(
                collision=True,
                first_collision_t=contact,
                min_dist_until_contact=minimum,
                brake_count=len(clipped),
                brake_duration_s=activity["total_duration_s"],
                brake_onset_t=clipped[0]["start_t"] if clipped else None,
                min_dist=minimum,
                false_brake=bool(benign and clipped),
                metrics_until_t=contact,
            )
        result[output_key][key] = {
            **scan_data,
            **({"follower": rear} if rear is not None else {}),
            "label": bundle.label,
            "first_collision_t": log.first_collision_t,
            "x": log.ego_x.tolist(),
            "y": log.ego_y.tolist(),
            "v": log.ego_v.tolist(),
            "a": log.ego_a.tolist(),
            "heading": headings,
            "ttc": [float(x) if np.isfinite(x) else None for x in log.ttc],
            "action": log.action,
            "distance": distances,
            "trace": recorder.frames,
            "executed_steps": log.executed_steps,
            "braking": activity,
            "comfort": {"max_decel": decel.tolist(), "peak_jerk": jerk.tolist()},
            "summary": {
                k: (
                    None
                    if isinstance(v, float) and not np.isfinite(v)
                    else v.item() if isinstance(v, np.generic) else v
                )
                for k, v in summary.items()
            },
        }
    keys = ("left", "right") if panel_mode else systems
    onsets = [result[output_key][k]["summary"]["brake_onset_t"] for k in keys]
    result["lead_time_s"] = (
        float(onsets[0] - onsets[1]) if all(t is not None for t in onsets) else None
    )
    return result
