import { t } from "./portal-i18n.js";
import { element, fmt, label, metrics, selectField } from "./portal-charts.js";
import { btn, playback } from "./portal-playback.js";

const ROAD = { width: 750, height: 230, origin: 195, scale: 10, markerSpacing: 10 };

function drawRoad(ctx, egoX) {
  const { width, height, origin, scale, markerSpacing } = ROAD;
  ctx.fillStyle = "#3b4859";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#273444";
  ctx.fillRect(0, 25, width, 162);
  ctx.fillStyle = "#eef3f8";
  ctx.fillRect(0, 24, width, 2);
  ctx.fillRect(0, 186, width, 2);
  ctx.font = "600 13px system-ui";
  const leftEdge = egoX - origin / scale;
  const rightEdge = leftEdge + width / scale;
  const first = Math.floor(leftEdge / markerSpacing) * markerSpacing;
  for (let meters = first; meters <= rightEdge; meters += markerSpacing) {
    const x = origin + (meters - egoX) * scale;
    ctx.fillStyle = "#e2e9f0";
    ctx.fillRect(x, 104, 48, 3);
    ctx.fillRect(x - 2, 10, 4, 8);
    ctx.fillRect(x - 2, 193, 4, 7);
    ctx.fillStyle = "#d7e0eb";
    ctx.fillText(meters + " m", x + 6, 213);
  }
}

function drawReplayVehicle(ctx, x, y, heading, color, braking = false) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(-heading);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.roundRect(-25, -13, 50, 26, 5);
  ctx.fill();
  ctx.fillStyle = "#fff9";
  ctx.fillRect(8, -10, 8, 20);
  if (braking) {
    ctx.shadowColor = "#ff585f";
    ctx.shadowBlur = 16;
    ctx.fillStyle = "#ff585f";
    for (const offset of [-9, 4]) ctx.fillRect(-29, offset, 8, 5);
  }
  ctx.restore();
}

function renderRoadReplay(replay) {
  const agent = replay.agents[0];
  const sides = Object.entries(replay.systems).map(([key, side]) => {
    const contact = side.first_collision_t;
    const collisionIndex = contact == null ? -1 : Math.max(0, replay.t.findLastIndex((t) => t <= contact));
    const collisionStep = collisionIndex < 0 ? 0 : replay.t[collisionIndex + 1] - replay.t[collisionIndex];
    const mode = element("strong", { className: "replay-mode" });
    const readings = element("span", { className: "replay-readings" });
    const bar = element("span", { className: "replay-speed-fill" });
    const canvas = element("canvas", { width: ROAD.width, height: ROAD.height,
      "aria-label": t("{system} overhead follow-camera view", { system: label(key) }) });
    const panel = element("div", { className: "replay-side" }, [
      element("div", { className: "replay-side-heading" }, [element("h4", { text: label(key) }), mode]),
      canvas,
      element("div", { className: "case-status" }, [
        readings, element("div", { className: "replay-speed-track", "aria-hidden": "true" }, [bar]),
      ]),
    ]);
    return { key, side, canvas, panel, mode, readings, bar, collisionIndex,
      collisionFraction: collisionStep > 0 ? (contact - replay.t[collisionIndex]) / collisionStep : 0 };
  });
  const summary = metrics([
    ["Initial gap", fmt(replay.params.gap_d) + " m"], ["Relative speed", fmt(replay.params.rel_v) + " m/s"],
    ...sides.map(({ key, side }) => [
      t("{system} first brake", { system: label(key) }),
      side.summary.brake_onset_t == null ? "No braking" : fmt(side.summary.brake_onset_t) + " s",
    ]),
  ]);
  const valueAt = (values, index, fraction) =>
    values[index] + ((values[index + 1] ?? values[index]) - values[index]) * fraction;
  const maxSpeed = Math.max(1, ...sides.flatMap(({ side }) => side.v));
  const frames = playback(replay.t, (index, fraction, now) => {
    for (const lane of sides) {
      const { key, side, canvas, panel, mode, readings, bar } = lane;
      const stopped = lane.collisionIndex >= 0 && now >= side.first_collision_t;
      const k = stopped ? lane.collisionIndex : index;
      const blend = stopped ? lane.collisionFraction : fraction;
      const at = (values) => valueAt(values, k, blend);
      const egoX = at(side.x);
      const speed = at(side.v);
      const braking = !stopped && side.action[k] === "brake";
      const ctx = canvas.getContext("2d");
      const x = (value) => ROAD.origin + (value - egoX) * ROAD.scale;
      const y = (value) => 147 - value * 23.4;
      drawRoad(ctx, egoX);
      drawReplayVehicle(ctx, x(at(agent.x)), y(at(agent.y)), at(agent.heading), "#a475f9");
      drawReplayVehicle(ctx, ROAD.origin, y(at(side.y)), at(side.heading),
        key === "reactive" ? "#4e91e9" : "#32a164", braking);

      panel.dataset.motion = stopped ? "contact" : braking ? "braking" : "cruising";
      const action = t(stopped ? "Contact · Frozen" : braking ? "Braking" : "Cruising");
      if (mode.textContent !== action) mode.textContent = action;
      const acceleration = !stopped && side.a[k] != null ? " · " + side.a[k].toFixed(1) + " m/s²" : "";
      const ttc = side.ttc[k] == null ? "—" : fmt(side.ttc[k]) + " s";
      const reading = speed.toFixed(1) + " m/s" + acceleration + " · TTC " + ttc;
      if (readings.textContent !== reading) readings.textContent = reading;
      bar.style.width = 100 * speed / maxSpeed + "%";
    }
  }, { smooth: true, scrubbable: false });

  const events = sides.flatMap(({ key, side }) => [
    { time: side.summary.brake_onset_t, text: t("Jump to {system} first brake", { system: label(key) }) },
    { time: side.first_collision_t, text: t("Jump to {system} contact", { system: label(key) }) },
  ]).filter(({ time }) => Number.isFinite(time)).sort((a, b) => a.time - b.time);
  const eventButtons = events.map(({ time, text }) => {
    const button = btn(text, () => frames.seekTime(time));
    button.title = fmt(time) + " s";
    return button;
  });
  return element("div", { className: "replay" }, [
    summary,
    element("p", { className: "muted follow-note", text: "Same scale in both views. Road markers every 10 m. Purple shows the cut-in vehicle." }),
    element("div", { className: "replay-sides" }, sides.map(({ panel }) => panel)),
    frames.controls,
    element("div", { className: "event-buttons" }, eventButtons),
  ]);
}

/** Render completed synthetic replay data using only the caller's named presets. */
export function laneReplayCard({ title, replays, presets, defaultPreset }) {
  const choices = presets.filter(([key]) => Object.hasOwn(replays, key));
  if (!choices.length) return null;
  const initial = choices.some(([key]) => key === defaultPreset) ? defaultPreset : choices[0][0];
  const body = element("div");
  const select = (key) => body.replaceChildren(renderRoadReplay(replays[key]));
  const card = element("section", { className: "panel replay lane-replay-card" }, [
    element("h3", { text: title }),
  ]);
  if (choices.length > 1) card.append(selectField("Case preset", choices, initial, select));
  card.append(body);
  select(initial);
  return card;
}
