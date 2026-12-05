"""Experiment entry points and the artifacts exposed by the local portal."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    id: str
    title: str
    group: str
    description: str
    script: str | None
    args: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    report: str = "README.md"
    availability: str = "available"
    inputs: tuple[str, ...] = ()
    reports_progress: bool = False

    def public(self):
        repository = "https://github.com/A1motoro/gabey/blob/main"
        return {
            "id": self.id,
            "title": self.title,
            "group": self.group,
            "description": self.description,
            "command": (
                " ".join(("python", f"experiments/{self.script}.py", *self.args))
                if self.script
                else None
            ),
            "report": f"{repository}/{self.report}",
            "availability": self.availability,
        }


EXPERIMENTS = {
    experiment.id: experiment
    for experiment in (
        Experiment(
            "exp00-l1",
            "CV and TTC Baseline",
            "Scenarios and Prediction",
            "Measure prediction error on analytical trajectories and compare when each system first brakes in a fixed cut-in.",
            "exp00_l1_baseline",
            sources=("figures/l1-baseline",),
            report="docs/l1-validation.md",
        ),
        Experiment(
            "exp00-scenes",
            "Synthetic Scenarios and Risk Map",
            "Scenarios and Prediction",
            "Classify cut-ins, lead-vehicle braking, and crossing scenarios by whether a collision would occur without braking.",
            "exp00_scenarios",
            sources=(
                "figures/exp00_scenario_geometry.png",
                "figures/exp00_lateral_accel.png",
                "figures/exp00_danger_map.png",
                "logs/exp00_scenarios.csv",
                "logs/exp00_summary.md",
            ),
            report="docs/scenarios.md",
        ),
        Experiment(
            "exp00-cv",
            "CV Error in Accelerating Cut-ins",
            "Scenarios and Prediction",
            "Compare CV trajectory error at different cut-in accelerations and lane-change phases.",
            "exp00_cv_ade",
            sources=("figures/exp00_cv_ade.png", "logs/exp00_cv_ade.csv"),
            report="docs/CA_scenario_support.md",
        ),
        Experiment(
            "exp01",
            "Predictor ADE and FDE",
            "Scenarios and Prediction",
            "Compare CV, CA, CTRV, LR, neural predictors, and Oracle at the same forecast start times.",
            "exp01_predictor_ade",
            ("--include-lr", "--include-nn", "--include-waymo-clips"),
            ("figures/l3-predictors",),
            "docs/l2-validation.md",
        ),
        Experiment(
            "closed-loop",
            "Closed-Loop CA Cut-ins",
            "Closed-Loop Evaluation",
            "Compare six braking or prediction configurations on the same set of accelerating cut-ins.",
            "c_l2_closed_loop",
            sources=("logs/c_l2_closed_loop",),
            report="docs/C_L2_closed_loop.md",
        ),
        Experiment(
            "exp02",
            "Collision and False Braking Trade-off",
            "Closed-Loop Evaluation",
            "Compare collision rates, false braking rates, and TTC thresholds across a mixed set of scenarios.",
            "exp02_threshold_sweep",
            ("--quick",),
            ("figures/exp02_tradeoff.png", "logs/exp02.csv", "logs/exp02_summary.json"),
            "docs/results.md",
        ),
        Experiment(
            "exp03",
            "Cut-in Failure Boundaries",
            "Closed-Loop Evaluation",
            "Map baseline risk, avoided collisions, and collisions by initial gap and relative speed.",
            "exp03_failure_boundary",
            ("--quick",),
            ("figures/exp03_boundaries.png", "logs/exp03.csv", "logs/exp03_summary.json"),
            "docs/results.md",
        ),
        Experiment(
            "exp04",
            "Sensitivity to Perception Delay",
            "Closed-Loop Evaluation",
            "Planned evaluation of perception delays from 0 to 300 ms. The repository currently has a placeholder script.",
            None,
            report="experiments/exp04_latency.py",
            availability="planned",
        ),
        Experiment(
            "exp05",
            "Cut-in Braking Lead Time",
            "Closed-Loop Evaluation",
            "Compare first brake times for Reactive, CV, and CTRV, including cases where one or neither system brakes.",
            "exp05_cut_in_lead_time",
            ("--quick",),
            ("figures/exp05_lead_time.png", "logs/exp05*.csv", "logs/exp05_summary.json"),
            "docs/results.md",
        ),
        Experiment(
            "exp06",
            "Synthetic Cut-in Comparison",
            "Case Studies and Extensions",
            "Replay a standard cut-in, a benign cut-in, and a collision case. Explore the parameter sweep results.",
            "exp06_demo_comparison",
            ("--quick",),
            sources=("logs/cut-in-demo",),
            report="docs/cut_in_demo.md",
            reports_progress=True,
        ),
        Experiment(
            "exp07",
            "Waymo Road Cases",
            "Case Studies and Extensions",
            "Replay a hazardous cut-in and a false braking case, and compare prediction error and braking on recorded clips.",
            "exp07_real_clip",
            sources=(
                "figures/exp07_real_*.png",
                "logs/exp07_real_*.csv",
                "logs/exp07_real_summary.json",
            ),
            report="docs/L3_waymo_case_study.md",
        ),
        Experiment(
            "exp08",
            "2D LiDAR Perception",
            "Case Studies and Extensions",
            "Compare ground-truth and LiDAR observations and replay scan points, detection boxes, and tracks under occlusion.",
            "exp08_lidar_perception",
            ("--quick", "--systems", "reactive", "cv"),
            ("figures/lidar-perception",),
            report="docs/2d_lidar_guide.md",
            inputs=("examples/lidar_viewer.html",),
        ),
        Experiment(
            "exp09",
            "Front and Rear Collisions with Staged Braking",
            "Case Studies and Extensions",
            "Compare front and rear collision outcomes across follower reaction times, gaps, and braking strategies.",
            "exp09_rear_end_safety",
            ("--quick",),
            ("figures/rear-end", "logs/rear-end"),
            "experiments/exp09_rear_end_safety.py",
        ),
    )
}
