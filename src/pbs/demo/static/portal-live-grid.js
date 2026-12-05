import { element, fmt, label } from "./portal-charts.js";
import { t } from "./portal-i18n.js";

const systems = ["reactive", "cv"];
const durationMs = 1000;

export function createLiveGrid() {
  const progress = element("progress", { max: 1, value: 0, "aria-label": "Batch progress" });
  const count = element("strong", { role: "status", "aria-live": "polite" });
  const bars = element("div", { className: "sweep-bars", "aria-label": "Outcome counts" });
  const tiles = Array.from({ length: 9 }, () => {
    const heading = element("strong", { text: "Waiting" });
    const rows = systems.map((system) => {
      const agent = element("span", { className: "mini-agent" });
      const ego = element("span", { className: "mini-ego" });
      const road = element("div", { className: "mini-road", "aria-hidden": "true" }, [ego, agent]);
      const reading = element("span", { className: "mini-outcome", text: "—" });
      return { system, road, ego, agent, reading, node: element("div", { className: "mini-system" }, [
        element("strong", { text: label(system) }), road, reading,
      ]) };
    });
    const node = element("article", { className: "sweep-tile" }, [heading, ...rows.map((row) => row.node)]);
    return { node, heading, rows, result: null, started: null };
  });
  const replay = element("button", { type: "button", text: "Replay nine cases", disabled: "" });
  const root = element("section", { className: "sweep-board panel" }, [
    element("header", { className: "sweep-header" }, [
      element("div", {}, [element("h3", { text: "Nine Fixed Cut-in Cases" }),
        element("p", { className: "muted", text: "Each tile replays simulated trajectories. The bars count all completed cases." })]),
      replay,
    ]),
    element("div", { className: "sweep-progress" }, [progress, count]),
    element("div", { className: "sweep-layout" }, [
      element("div", { className: "sweep-grid" }, tiles.map(({ node }) => node)),
      element("aside", { className: "sweep-summary" }, [
        element("h4", { text: "Outcomes so far" }), bars,
      ]),
    ]),
  ]);

  let frame;
  let latest;

  function draw(tile, now) {
    if (!tile.result) return false;
    const time = tile.result.time;
    const elapsed = tile.started == null ? time.at(-1) : (now - tile.started) / durationMs;
    const finished = elapsed >= time.at(-1);
    for (const { system, road, ego, agent, reading } of tile.rows) {
      const side = tile.result.systems[system];
      const hit = side.contact != null && elapsed >= side.contact;
      const sample = Math.min(elapsed, side.contact ?? time.at(-1));
      const index = Math.max(0, time.findLastIndex((value) => value <= sample));
      const next = time[index + 1];
      const fraction = next == null ? 0 : (sample - time[index]) / (next - time[index]);
      const at = (values) => values[index] + ((values[index + 1] ?? values[index]) - values[index]) * fraction;
      const gap = at(side.gap);
      const lateral = at(side.lateral);
      const position = 30 + gap * 2.25;
      agent.hidden = position < 0 || position > 100;
      agent.style.left = position + "%";
      agent.style.top = Math.max(17, Math.min(70, 70 - lateral * 15)) + "%";
      ego.dataset.motion = hit ? "contact" : side.braking?.[index] ? "slow" : "";
      road.dataset.motion = hit ? "contact" : "";
      if (side.position) road.style.backgroundPositionX = (-4 * at(side.position)) + "px";
      const outcome = hit ? t("Collision") : finished ? t("No collision") : t("Replaying");
      if (reading.textContent !== outcome) reading.textContent = outcome;
      reading.dataset.outcome = hit ? "collision" : finished ? "clear" : "";
    }
    if (finished) tile.started = null;
    return !finished;
  }

  function animate(now) {
    frame = null;
    if (!root.isConnected) return;
    let moving = false;
    for (const tile of tiles) {
      if (tile.started != null && draw(tile, now)) moving = true;
    }
    if (moving) frame = requestAnimationFrame(animate);
  }

  function update(payload, { live = false } = {}) {
    if (!payload || (latest && latest.completed === payload.completed && latest.total === payload.total)) return;
    latest = payload;
    progress.max = payload.total;
    progress.value = payload.completed;
    count.textContent = t("{completed} / {total} cases complete", payload);
    const rows = Object.entries(payload.counts).sort(([left], [right]) => left.localeCompare(right));
    bars.replaceChildren(...rows.map(([name, value]) => element("div", { className: "sweep-category" }, [
      element("div", {}, [element("span", { text: label(name) }), element("strong", { text: value })]),
      element("progress", { max: payload.total, value, "aria-label": label(name) }),
    ])));
    payload.slots.forEach(({ gap, relative_speed: speed, result }, index) => {
      const tile = tiles[index];
      tile.heading.textContent = t("{gap} m gap · {speed} m/s", { gap: fmt(gap), speed: fmt(speed) });
      if (!result || tile.result) return;
      tile.result = result;
      tile.started = live ? performance.now() : null;
      draw(tile, performance.now());
    });
    replay.disabled = !tiles.some((tile) => tile.result);
    if (live && frame == null) frame = requestAnimationFrame(animate);
  }

  replay.addEventListener("click", () => {
    const now = performance.now();
    for (const tile of tiles) if (tile.result) tile.started = now;
    if (frame == null) frame = requestAnimationFrame(animate);
  });

  count.textContent = t("Waiting for the experiment to start");
  return { root, update };
}
