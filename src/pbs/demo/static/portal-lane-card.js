import { t } from "./portal-i18n.js";
import { ENTITY_COLORS, element, fmt, label, metrics, selectField } from "./portal-charts.js";
import { burst, car, context, road, scaleBar, shade, view } from "./portal-road.js";
import { btn, playback } from "./portal-playback.js";

const VIEW_METRES = 46;
const LANES = [-1.75, 1.75, 5.25];

function drawLane(canvas, state) {
  canvas.lastState = state;
  if (!canvas.resizeWatch) {
    // The first frame can be drawn before the card is in the page; redraw once it has a size.
    canvas.resizeWatch = new ResizeObserver(() => drawLane(canvas, canvas.lastState));
    canvas.resizeWatch.observe(canvas);
  }
  const { egoX, egoY, egoHeading, agentX, agentY, agentHeading, color, braking, contact } = state;
  const [ctx, width, height] = context(canvas);
  if (!width || !height) return;
  const scale = Math.min(width / VIEW_METRES, height / 10.5);
  const v = view(width, height, egoX + (width * 0.2) / scale, 1.75, scale);
  road(ctx, v, { lines: LANES.map((y) => [[v.cx - 300, y], [v.cx + 300, y]]), lane: 3.5, mapped: false });
  car(ctx, v, agentX, agentY, agentHeading, { color: "#8a96a2", label: t("Cut-in") });
  car(ctx, v, egoX, egoY, egoHeading, { color, brake: braking ? "hard" : "off", label: t("Ego") });
  if (contact) burst(ctx, v, (egoX + agentX) / 2, (egoY + agentY) / 2);
  scaleBar(ctx, v);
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
    const canvas = element("canvas", { className: "lane-canvas",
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
      drawLane(canvas, {
        egoX, egoY: at(side.y), egoHeading: at(side.heading),
        agentX: at(agent.x), agentY: at(agent.y), agentHeading: at(agent.heading),
        color: shade(ENTITY_COLORS[key] || "#1f6fd1", -.1), braking, contact: stopped,
      });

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
    element("p", { className: "muted follow-note", text: "Same scale in both views. Grey car: the cut-in vehicle. Brake lights glow while the system brakes." }),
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
