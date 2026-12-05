import { t } from "./portal-i18n.js";
import { chart, csv, element, fmt, label, metrics, number, selectField, truth } from "./portal-charts.js";
import { laneReplayCard } from "./portal-lane-card.js";
import { btn, playback } from "./portal-playback.js";

const pages = {
  "exp00-l1": "Analytical cases verify the implementation. The original results below include the CV and Reactive cut-in timelines.",
  "exp00-scenes": "Each point represents one cut-in. Its color shows what happens when the ego vehicle never brakes.",
  "exp00-cv": "Compare CV error before and after the cut-in by grouping forecast samples by acceleration and start time.",
  exp01: "ADE is the average displacement error over the forecast horizon. FDE is the error at the final forecast step.",
  "closed-loop": "Every system runs the same CA cut-ins. Braking and collisions are evaluated on the closed-loop trajectories.",
  exp02: "Collision rates use hazardous scenarios as the denominator. False braking rates use scenarios where braking is unnecessary. Late contacts are counted separately.",
  exp03: "Each point represents one initial gap and relative speed. Switch systems and thresholds to compare outcomes.",
  exp05: "For scenarios where both systems brake, lead time is the Reactive brake onset minus the predictive brake onset.",
  exp06: "Both systems replay the same road and starting conditions. A panel freezes at first contact.",
  exp07: "The trajectories come from frozen Waymo clips. The two illustrative cases are separate from the primary set of five cut-ins and five controls.",
  exp08: "Gray vehicles show ground truth. Detection boxes and tracks come from the scan points. Read first brake time alongside braking duration.",
  exp09: "The collision-free rate is the share of hazardous scenarios with neither front nor rear contact. Results depend on the follower model.",
};

const colors = { "No braking needed": "#b3bac2", "Collision avoided": "#1a7f37", "Collision": "#c9302c", "Late contact": "#e08a2c" };
const xy = (rows, x, y, group) => rows.filter((row) => Number.isFinite(number(row[x])) && Number.isFinite(number(row[y])))
  .map((row) => ({ x: number(row[x]), y: number(row[y]), group: row[group] }));
const grouped = (rows, key) => Object.groupBy
  ? Object.groupBy(rows, key)
  : rows.reduce((map, row) => ((map[key(row)] ??= []).push(row), map), Object.create(null));
const means = (rows, keys, value) => Object.values(grouped(rows, (row) => JSON.stringify(keys.map((key) => row[key]))))
  .map((group) => ({ ...group[0], [value]: group.reduce((sum, row) => sum + number(row[value]), 0) / group.length }));
const unique = (rows, key) => [...new Set(rows.map((row) => row[key]))];
function switchChart(values, title, renderer, initial = values[0]?.[0]) {
  const result = element("div");
  const update = (value) => result.replaceChildren(renderer(value));
  if (!values.length) return element("p", { text: "This run produced no data to filter." });
  update(initial);
  return element("div", { className: "filtered-chart" }, [
    selectField(title, values, initial, update), result,
  ]);
}

function dataLoad(files) {
  const byName = new Map(files.map((file) => [file.name, file.url]));
  const read = async (name) => {
    if (!byName.has(name)) return name.endsWith(".json") ? {} : [];
    const response = await fetch(byName.get(name));
    if (!response.ok) throw new Error("Could not load experiment artifacts.");
    return name.endsWith(".json") ? response.json() : csv(await response.text());
  };
  return { read, byName };
}

const accuracy = (rows, group, metric = "ade_m") => chart({
  title: metric === "ade_m" ? "Average Displacement Error (ADE)" : "Final Displacement Error (FDE)",
  rows: xy(rows, "horizon_s", metric, group), xLabel: "Forecast horizon (s)", yLabel: "Error (m)",
});

const scenarios = (rows, collisionKey) => rows.filter((row) =>
  Number.isFinite(number(row.gap_d)) && Number.isFinite(number(row.rel_v))).map((row) => {
  const group = row.label === "late_contact" ? "Late contact"
    : truth(row.benign) ? "No braking needed"
      : truth(row[collisionKey]) ? "Collision" : "Collision avoided";
  return { x: number(row.gap_d), y: number(row.rel_v), group, color: colors[group],
    detail: t("{group} · Initial gap {gap} m · Relative speed {speed} m/s", {
      group: t(group), gap: row.gap_d, speed: row.rel_v,
    }) };
});

async function visuals(id, read, focused) {
  switch (id) {
    case "exp00-l1": {
      const rows = await read("cv_ade_fde.csv");
      return [accuracy(rows, "fixture"), accuracy(rows, "fixture", "fde_m")];
    }
    case "exp00-scenes": {
      const rows = await read("exp00_scenarios.csv");
      return [
        chart({ title: "Cut-in Outcomes Without Braking", rows: scenarios(rows.filter((row) => row.kind === "cut_in"), "collision"),
          view: "heat", xLabel: "Initial gap (m)", yLabel: "Relative speed (m/s)" }),
        chart({ title: "Scenario Counts by Type", view: "bar", xLabel: "Scenario type", yLabel: "Samples",
          rows: Object.entries(grouped(rows, (row) => row.kind)).flatMap(([kind, subset]) => [
            { x: kind, y: subset.filter((row) => truth(row.benign)).length, group: "No braking needed" },
            { x: kind, y: subset.filter((row) => !truth(row.benign)).length, group: "Hazardous" },
          ]) }),
      ];
    }
    case "exp00-cv": {
      const rows = await read("exp00_cv_ade.csv");
      return [chart({ title: "CV Error by Forecast Start Time",
        rows: means(rows, ["t0", "a_cutter"], "ade_m").map((row) => ({
          x: number(row.t0), y: number(row.ade_m), group: `${row.a_cutter} m/s²`,
        })), xLabel: "Forecast start time (s)", yLabel: "ADE (m)" })];
    }
    case "exp01": {
      const rows = await read("predictor_ade_fde.csv");
      return [switchChart(unique(rows, "family").map((key) => [key, label(key)]), "Scenario type", (value) => {
        const subset = rows.filter((row) => row.family === value);
        return element("div", { className: "charts" }, [accuracy(subset, "model"), accuracy(subset, "model", "fde_m")]);
      })];
    }
    case "closed-loop": {
      const [rows, timeline] = await Promise.all([read("runs.csv"), read("timeline.csv")]);
      const cases = unique(rows, "case_id");
      return [chart({ title: "Collisions and False Braking in CA Cut-ins", view: "bar", xLabel: "System", yLabel: "Scenarios",
        rows: Object.entries(grouped(rows, (row) => row.system)).flatMap(([system, subset]) => [
          { x: system, y: subset.filter((row) => truth(row.collision)).length, group: "Collision" },
          { x: system, y: subset.filter((row) => truth(row.false_brake)).length, group: "False braking" },
        ]) }), switchChart(cases.map((id) => [id, id]), "Choose a scenario", (id) => chart({
          title: "Ego Vehicle Speed Over Time", xLabel: "Time (s)", yLabel: "Ego speed (m/s)",
          rows: xy(timeline.filter((row) => row.case_id === id && !truth(row.after_contact)), "time_s", "ego_v_mps", "system"),
        }))];
    }
    case "exp02": {
      const summary = await read("exp02_summary.json");
      return [
        metrics([["All scenarios", summary.n_scenarios], ["Hazardous", summary.n_dangerous_scenarios],
          ["No braking needed", summary.n_benign_scenarios], ["Late contact", summary.n_late_contact_scenarios]]),
        chart({ title: "Collision and False Braking Rates by System", note: "Each point represents a system and a TTC threshold.",
          view: "scatter", percent: true, xLabel: "False braking rate (%)", yLabel: "Collision rate (%)",
          rows: (summary.tradeoff || []).filter((row) => row.false_brake_rate != null && row.collision_rate != null)
            .map((row) => ({ x: 100 * row.false_brake_rate, y: 100 * row.collision_rate, group: row.system,
              detail: t("{system} · TTC {threshold} s · False braking {falseBrake}% · Collision {collision}%", {
                system: label(row.system), threshold: row.threshold,
                falseBrake: fmt(100 * row.false_brake_rate), collision: fmt(100 * row.collision_rate),
              }) })) }),
      ];
    }
    case "exp03": {
      const [rows, summary] = await Promise.all([read("exp03.csv"), read("exp03_summary.json")]);
      const options = unique(rows, "system").flatMap((system) => unique(rows.filter((row) => row.system === system), "threshold")
        .map((threshold) => [`${system}/${threshold}`, `${label(system)} · ${threshold} s`]));
      return [chart({ title: "Collision Avoidance in Hazardous Scenarios", view: "bar", percent: true, xLabel: "System", yLabel: "Collision avoidance rate",
        rows: Object.entries(summary.rescue?.fixed_2s || {}).map(([key, value]) => ({ x: key, y: 100 * value })),
        note: "Fixed TTC threshold of 2 s." }),
        switchChart(options, "System and threshold", (value) => chart({
          title: "Closed-Loop Outcomes by Initial Cut-in Conditions", rows: scenarios(rows.filter((row) => `${row.system}/${row.threshold}` === value), "collision"),
          view: "heat", xLabel: "Initial gap (m)", yLabel: "Relative speed (m/s)",
        }), options.some(([key]) => key === "cv/2.0") ? "cv/2.0" : options[0]?.[0]),
      ];
    }
    case "exp05": {
      const summary = await read("exp05_summary.json");
      return [chart({ title: "Median Lead Time When Both Systems Brake", view: "bar", xLabel: "Predictive system", yLabel: "Lead time (s)",
        rows: Object.entries(summary.median_lead_time_s || {}).map(([key, value]) => ({ x: key, y: value })) }),
      chart({ title: "Which Systems Braked", view: "bar", xLabel: "Predictive system", yLabel: "Scenarios",
        rows: (summary.counts || []).map((row) => ({ x: row.system, y: row.n, group: row.brake_status })) })];
    }
    case "exp06": {
      const [replays, summary] = await Promise.all([read("replays.json"), read("summary.json")]);
      const graph = chart({ title: t("Outcomes Across the Parameter Grid · {count} scenarios", { count: fmt(summary.n) }), view: "bar",
        xLabel: "Outcome", yLabel: "Scenarios",
        rows: Object.entries(summary.counts || {}).map(([key, value]) => ({
          x: ({ tie_safe: "Both safe", predict_safety: "CV avoids", reactive_safety: "Reactive avoids",
            both_collision: "Both collide", reactive_control_margin: "Reactive leads",
            predict_control_margin: "CV leads", tradeoff: "Trade-off" })[key] || key,
          y: value, group: key, detail: `${label(key)} · ${t("{count} scenarios", { count: value })}`,
        })), note: "Counts come from the quick parameter grid." });
      const replay = laneReplayCard({
        title: "Reactive and CV Road Replay",
        replays,
        presets: [["standard", "Standard cut-in"], ["benign", "No braking needed"], ["contact", "Contact case"]],
        defaultPreset: "standard",
      });
      return replay ? [replay, graph] : [graph];
    }
    case "exp07": {
      const [timeline, cases, errors] = await Promise.all([
        read("exp07_real_timelines.csv"), read("exp07_real_cases.csv"), read("exp07_real_accuracy.csv"),
      ]);
      const choices = unique(cases, "clip").map((id) => [id, cases.some((row) => row.clip === id && truth(row.false_brake))
        ? "False braking case" : "Hazardous cut-in"]).reverse();
      return [switchChart(choices, "Waymo case", (id) => waymoReplay(id, timeline, cases)),
        accuracy(means(errors.filter((row) => row.cohort === "primary"), ["group", "horizon_s"], "ade_m"), "group")];
    }
    case "exp08": {
      const [scans, rows] = await Promise.all([read("scans.json"), read("summary.csv")]);
      const cases = Object.keys(scans.runs || {}).map((key) => [key, {
        cut_in: "Unoccluded cut-in",
        occluded_cut_in: "Cut-in after occlusion",
        adjacent_partial_occlusion: "Adjacent vehicle, partially occluded",
        lead_brake: "Lead vehicle braking",
        waymo: "Reconstructed Waymo trajectory",
      }[key] || key]);
      return [switchChart(cases, "LiDAR scenario", (key) => {
        const item = scans.runs[key];
        const systems = Object.entries(item.systems);
        const subset = rows.filter((row) => row.scenario === key);
        return element("div", { className: "charts" }, [
          switchChart(systems.map(([name]) => [name, label(name)]), "Predictive system", (name) =>
            lidarReplay(item.systems[name]), item.systems.cv ? "cv" : systems[0]?.[0]),
          ...(focused ? [] : [chart({ title: "First Brake Time with Ground Truth vs. LiDAR", view: "bar", xLabel: "System", yLabel: "First brake time (s)",
            note: "Only runs with braking are plotted. The CSV includes braking durations and collision records.",
            rows: subset.map((row) => ({ x: row.system, y: number(row.first_brake_t),
              group: row.observations === "truth" ? "Ground truth" : "LiDAR observations" })) })]),
        ]);
      }, scans.runs?.occluded_cut_in ? "occluded_cut_in" : cases[0]?.[0])];
    }
    case "exp09": {
      const summary = await read("exp09_summary.json");
      const variants = Object.values(summary.variants || {});
      return [chart({ title: "Front and Rear Collision Outcomes in Hazardous Scenarios", view: "bar", percent: true, xLabel: "System and strategy", yLabel: "Share of scenarios",
        rows: variants.flatMap((row) => {
          const key = row.label.replace(/Reactive/g, "R").replace(/Binary/g, "B").replace(/Staged/g, "S");
          return [
            { x: key, y: 100 * row.dangerous_front_collision_rate, group: "Front collision", detail: `${row.label} · ${t("Front collision")} ${fmt(100 * row.dangerous_front_collision_rate)}%` },
            { x: key, y: 100 * row.dangerous_rear_collision_rate, group: "Rear collision", detail: `${row.label} · ${t("Rear collision")} ${fmt(100 * row.dangerous_rear_collision_rate)}%` },
            { x: key, y: 100 * row.dangerous_safe_both_rate, group: "Collision-free", detail: `${row.label} · ${t("Collision-free")} ${fmt(100 * row.dangerous_safe_both_rate)}%` },
          ];
        }), note: "R = Reactive, B = binary braking, S = staged braking." })];
    }
    default: return [];
  }
}

function waymoReplay(id, timeline, results) {
  const series = timeline.filter((row) => row.clip === id);
  const times = unique(series, "t_s");
  const rows = results.filter((row) => row.clip === id);
  const readings = element("div", { className: "waymo-frame", "aria-live": "off" });
  const content = element("section", { className: "panel replay" }, [
    element("h3", { text: "Waymo Timeline Replay" }),
    element("p", { className: "muted", text: t("Clip {id} · circular collision model · illustrative case", { id }) }),
    metrics(rows.map((row) => [t("{system} first brake", { system: label(row.system) }), row.brake_onset_t ? `${fmt(row.brake_onset_t)} s` : "No braking"])),
  ]);
  if (!times.length) return content;
  const frames = playback(times, (index) => {
    readings.replaceChildren(...series.filter((row) => row.t_s === times[index]).map((row) => {
      const mode = !truth(row.executed) ? "Finished" : row.action === "brake" ? "Braking" : "Cruising";
      return element("div", {}, [element("strong", { text: label(row.system) }),
        element("span", { text: `${t(mode)} · ${fmt(row.ego_v_mps)} m/s · TTC ${fmt(row.ttc_s)}${Number.isFinite(number(row.ttc_s)) ? " s" : ""}` })]);
    }));
  });
  content.append(readings, frames.controls, element("div", { className: "event-buttons" }, rows
    .filter((row) => row.brake_onset_t)
    .map((row) => btn(t("Jump to {system} first brake", { system: label(row.system) }), () =>
      frames.seek(times.findIndex((time) => number(time) >= number(row.brake_onset_t) - 1e-8))))));
  const speed = chart({ title: "Ego Vehicle Speed", rows: xy(series, "t_s", "ego_v_mps", "system"),
    xLabel: "Time (s)", yLabel: "Speed (m/s)" });
  return element("div", { className: "charts" }, [content, speed]);
}

function lidarReplay(run) {
  const canvas = element("canvas", { width: "1000", height: "345", className: "lidar-canvas",
    "aria-label": "Overhead view of ground-truth vehicles, LiDAR scan points, detection boxes, and tracks" });
  const status = element("p", { className: "case-status" });
  const sideMetrics = metrics([
    ["Ground-truth first brake", run.truth_summary.first_brake_t == null ? "No braking" : fmt(run.truth_summary.first_brake_t) + " s"],
    ["LiDAR first brake", run.summary.first_brake_t == null ? "No braking" : fmt(run.summary.first_brake_t) + " s"],
    ["First LiDAR braking episode", fmt(run.summary.first_brake_duration_s) + " s"],
  ]);
  const legendItems = [["#9aa6b2", "Ground-truth vehicles"], ["#5aa2ff", "Ego vehicle"], ["#3ddc97", "Scan points"],
    ["#ff9f4a", "Detection boxes"], ["#c69cff", "Tracks"]];
  const legend = element("div", { className: "lidar-legend" }, legendItems.map(([color, name]) =>
    element("span", {}, [element("i", { className: "swatch", style: "--series:" + color }), name])));
  const ctx = canvas.getContext("2d");
  const frames = playback(run.frames.map((frame) => frame.t), (index) => {
    const frame = run.frames[index];
    const scale = 18;
    const point = ([x, y]) => [135 + (x - frame.ego.xy[0]) * scale, 193 - (y - frame.ego.xy[1]) * scale];
    ctx.fillStyle = "#1b2228";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    // Ego frame reference: the ego lane centred on the ego vehicle.
    const [, laneMid] = point([frame.ego.xy[0], frame.ego.xy[1]]);
    ctx.fillStyle = "rgba(90,162,255,.07)";
    ctx.fillRect(0, laneMid - 1.75 * scale, canvas.width, 3.5 * scale);
    ctx.strokeStyle = "rgba(255,255,255,.08)";
    ctx.setLineDash([5, 6]);
    for (let x = 135; x < 1000; x += 90) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 345); ctx.stroke();
      ctx.fillStyle = "#8b97a3";
      ctx.font = "14px system-ui";
      ctx.fillText(((x - 135) / scale) + " m", x + 5, 328);
    }
    ctx.setLineDash([]);
    const box = (at, heading, length, width, color, dashed = false) => {
      ctx.save();
      ctx.translate(...point(at));
      ctx.rotate(-heading);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.strokeRect(-scale * length / 2, -scale * width / 2, scale * length, scale * width);
      ctx.restore();
    };
    box(frame.ego.xy, frame.ego.heading, 5, 2.5, "#5aa2ff");
    frame.truth.forEach((item) => box(item.center, item.heading, 5, 2.5, "#9aa6b2", true));
    ctx.fillStyle = "#3ddc97";
    for (const value of frame.points) {
      const [x, y] = point(value);
      ctx.fillRect(x - 1.65, y - 1.65, 3.3, 3.3);
    }
    frame.detections.forEach((item) => box(item.center, item.heading, item.length, item.width, "#ff9f4a"));
    for (const track of frame.tracks) {
      ctx.strokeStyle = "#c69cff";
      ctx.lineWidth = 2.5;
      ctx.setLineDash(track.observed ? [] : [4, 4]);
      ctx.beginPath();
      track.trail.forEach((value, i) => i ? ctx.lineTo(...point(value)) : ctx.moveTo(...point(value)));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    const action = t(frame.action === "brake" ? "Braking" : "Cruising");
    const observations = t("{points} scan points · {boxes} detection boxes · {tracks} tracks", {
      points: frame.points.length, boxes: frame.detections.length, tracks: frame.tracks.length,
    });
    status.textContent = action + " · " + observations;
  });
  return element("section", { className: "panel replay" }, [
    element("h3", { text: "2D LiDAR Replay" }), sideMetrics, legend, canvas, status, frames.controls,
  ]);
}

const figureNames = {
  "cv_ade_fde.png": "CV Error Curves", "cut_in_timeline.png": "Fixed Cut-in Timeline",
  "exp00_scenario_geometry.png": "Geometry of Three Scenario Types", "exp00_lateral_accel.png": "Lane-change Profile and Lateral Acceleration",
  "exp00_danger_map.png": "Hazard Map Without Braking", "exp00_cv_ade.png": "CV Error at Different Cut-in Accelerations",
  "exp01_predictor_ade.png": "Prediction Error by Model", "decelerating_cut_in.png": "Decelerating Cut-in Timeline",
  "exp02_tradeoff.png": "Collision vs. False Braking Rates", "exp03_boundaries.png": "Cut-in Failure Boundaries",
  "exp05_lead_time.png": "Cut-in Braking Lead Time", "exp07_real_ade.png": "Waymo Prediction Error",
  "exp07_real_clip_bev.png": "Recorded Trajectories, Overhead View", "exp07_real_timeline.png": "Hazardous Cut-in Timeline",
  "exp07_real_vs_synth.png": "Recorded and Synthetic Data Ranges", "overview.png": "Three LiDAR Scenarios, Overhead View",
  "exp09_bidirectional_outcomes.png": "Front and Rear Collision Outcomes",
  "exp09_rear_safety_boundary.png": "Follower Gap and Reaction Time Grid", "exp09_sandwich_timeline.png": "Front and Rear Conflict Timeline",
};

export function readLiveGrid(status) {
  return dataLoad(status.files).read("live_grid.json");
}

export async function renderResults(experiment, status, { focused = false } = {}) {
  const { read } = dataLoad(status.files);
  const cards = await visuals(experiment.id, read, focused);
  if (focused) {
    const indices = { exp03: [1], exp05: [0], exp06: [0], exp07: [0] }[experiment.id];
    const visible = indices ? indices.map((index) => cards[index]).filter(Boolean) : cards;
    return element("div", { className: "slide-results" }, visible);
  }
  const figures = status.files.filter((file) => file.name.endsWith(".png"));
  const files = status.files.filter((file) => !file.name.endsWith(".png"));
  const output = element("div", { className: "results" }, [
    element("p", { className: "method-note", text: pages[experiment.id] || "" }), ...cards,
  ]);
  if (figures.length) {
    const figure = element("div");
    const set = (name) => {
      const file = figures.find((candidate) => candidate.name === name);
      const caption = figureNames[name] || name;
      figure.replaceChildren(element("figure", {}, [
        element("a", { href: file.url, target: "_blank", rel: "noopener", "aria-label": t("Open original figure · {caption}", { caption: t(caption) }) }, [
          element("img", { src: file.url, alt: caption, loading: "lazy" }),
        ]),
        element("figcaption", { text: caption }),
      ]));
    };
    set(figures[0].name);
    output.append(element("section", { className: "panel originals" }, [
      element("h3", { text: "Original Experiment Figures" }),
      selectField("Figure", figures.map((file) => [file.name, figureNames[file.name] || file.name]), figures[0].name, set),
      figure,
    ]));
  }
  if (files.length) output.append(element("details", { className: "panel downloads" }, [
    element("summary", { text: t("Download Run Files ({count})", { count: files.length }) }),
    element("ul", {}, files.map((file) => element("li", {}, [
      element("a", { href: file.url, download: file.name, text: file.name }),
    ]))),
  ]));
  return output;
}
