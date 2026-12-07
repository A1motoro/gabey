/* Showcase slides built from recorded results (showcase_data.json, the Waymo scaling study)
   and from live simulator calls. Python owns every number; this module only draws. */
import { t } from "./portal-i18n.js";
import { ENTITY_COLORS, chart, element, fmt, label } from "./portal-charts.js";
import { laneReplayCard } from "./portal-lane-card.js";
import { ROAD_COLORS, modelCard } from "./portal-model.js";
import { renderResults } from "./portal-results.js";
import { burst, car, context, footprint, forecast, road, scaleBar, shade, sigma, view } from "./portal-road.js";

const SVG = "http://www.w3.org/2000/svg";
const pct = (v, d = 0) => `${fmt(100 * v, d)}%`;
const nLabel = (n) => n >= 1e6 ? `${n / 1e6}M` : n >= 1e3 ? `${n / 1e3}k` : String(n);

let dataRequest;
export function showcaseData() {
  dataRequest ??= fetch("/api/showcase-data").then(async (response) => {
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
    return body;
  });
  return dataRequest;
}

async function post(url, body) {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const json = await response.json();
  if (!response.ok) throw new Error(json.error || `HTTP ${response.status}`);
  return json;
}

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  return node;
}

function failed(error) {
  return element("p", { className: "empty panel", text: t("Could not load the recorded results. {message}", { message: error.message }) });
}

function panel(title, note, ...children) {
  return element("section", { className: "panel sc-card" }, [
    element("h3", { text: title }), ...(note ? [element("p", { className: "muted sc-note", text: note })] : []), ...children,
  ]);
}

function conclude(text) {
  return element("p", { className: "sc-conclude", text });
}

function kpis(items) {
  return element("dl", { className: "sc-kpis" }, items.map(([value, text, color]) =>
    element("div", { style: color ? `--series:${color}` : "" }, [element("dt", { text: value }), element("dd", { text })])));
}

function legendRow(items) {
  return element("div", { className: "sc-legend" }, items.map(([color, text, extra]) =>
    element("span", {}, [element("i", { style: `--series:${color}` }), t(text), ...(extra != null ? [element("b", { text: String(extra) })] : [])])));
}

/** A grid of coloured cells. xs/ys are the sampled axis values. */
function heatGrid({ xs, ys, cell, xLabel, yLabel, title, onPick, selected, compact = false }) {
  const cw = compact ? 18 : 26, ch = compact ? 14 : 20, left = 34, top = title ? 20 : 4, bottom = 30;
  const width = left + xs.length * cw + 6, height = top + ys.length * ch + bottom;
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "heat-grid", role: "img", "aria-label": title || "" });
  if (title) root.append(svg("text", { x: left, y: 13, class: "heat-title" }, title));
  const every = (n) => compact && n > 9 ? Math.ceil(n / 4) : n > 9 ? 2 : 1;
  ys.forEach((y, j) => j % every(ys.length) || root.append(svg("text", { x: left - 5, y: top + (ys.length - 1 - j) * ch + ch / 2 + 3, "text-anchor": "end", class: "heat-axis", "font-size": compact && xs.length > 9 ? 15 : 9 }, fmt(y, 0))));
  xs.forEach((x, i) => i % every(xs.length) || root.append(svg("text", { x: left + i * cw + cw / 2, y: top + ys.length * ch + 14, "text-anchor": "middle", class: "heat-axis", "font-size": compact && xs.length > 9 ? 15 : 9 }, fmt(x, 0))));
  if (xLabel) root.append(svg("text", { x: left + xs.length * cw / 2, y: height - 4, "text-anchor": "middle", class: "heat-axis-title" }, t(xLabel)));
  if (yLabel) root.append(svg("text", { x: 8, y: top + ys.length * ch / 2, "text-anchor": "middle", class: "heat-axis-title", transform: `rotate(-90 8 ${top + ys.length * ch / 2})` }, t(yLabel)));
  xs.forEach((x, i) => ys.forEach((y, j) => {
    const info = cell(x, y);
    if (!info) return;
    const rect = svg("rect", { x: left + i * cw + 1, y: top + (ys.length - 1 - j) * ch + 1, width: cw - 2, height: ch - 2, rx: 3, fill: info.color, class: "heat-cell" + (onPick ? " pickable" : "") });
    if (selected && selected(x, y)) rect.classList.add("selected");
    rect.append(svg("title", {}, info.title));
    if (onPick) {
      rect.setAttribute("tabindex", "0");
      rect.addEventListener("click", () => onPick(x, y));
      rect.addEventListener("keydown", (event) => { if (event.key === "Enter") onPick(x, y); });
    }
    root.append(rect);
  }));
  return root;
}

/* ================= 02 · Cut-in landscape (exp06, 252 cases) ================= */
const CATEGORY = {
  tie_safe: ["#cbd5cf", "Both safe"], predict_safety: [ENTITY_COLORS.cv, "Only CV avoids contact"],
  reactive_safety: [ENTITY_COLORS.reactive, "Only Reactive avoids contact"], both_collision: ["#c9302c", "Both collide"],
  predict_control_margin: ["#9cc0ef", "Both safe · CV brakes gentler"], reactive_control_margin: ["#ecb999", "Both safe · Reactive brakes gentler"],
  tradeoff: ["#a87600", "Metrics trade off"],
};

export function landscapeSlide() {
  const root = element("div", { className: "sc-landscape" }, [element("p", { className: "loading", text: "Loading recorded results…" })]);
  showcaseData().then(({ exp06 }) => {
    const { axes, rows, counts } = exp06;
    const key = (r) => `${r[0]}|${r[1]}|${r[2]}|${r[3]}`;
    const byKey = new Map(rows.map((r) => [key(r), r]));
    let picked = rows.find((r) => r[4] === "predict_safety" && r[2] === 0.5 && r[3] === 3) || rows[0];
    const replaySlot = element("div", { className: "sc-replay" });
    const caption = element("p", { className: "sc-pick" });
    const grids = element("div", { className: "sc-multiples" });
    function draw() {
      grids.replaceChildren(...axes.cut_in_t.flatMap((cut) => axes.lc_T.map((lc) => {
        const cellOf = (gap, rel) => byKey.get(`${gap}|${rel}|${cut}|${lc}`);
        return element("figure", {}, [element("figcaption", { className: "sc-mult-title", text: t("cut-in {cut} s · lane change {lc} s", { cut, lc }) }), heatGrid({
          xs: axes.gap_d, ys: axes.rel_v, compact: true,
          cell: (gap, rel) => {
            const r = cellOf(gap, rel);
            if (!r) return null;
            return { color: CATEGORY[r[4]]?.[0] || "#999", title: t("{gap} m · {rel} m/s · {outcome}", { gap, rel, outcome: t(CATEGORY[r[4]]?.[1] || r[4]) }) };
          },
          onPick: (gap, rel) => { picked = cellOf(gap, rel); draw(); replay(); },
          selected: (gap, rel) => picked && picked[0] === gap && picked[1] === rel && picked[2] === cut && picked[3] === lc,
        })]);
      })));
      grids.append(element("p", { className: "muted sc-axis-note", text: "x: initial gap (m) · y: relative speed ego − cut-in (m/s) · click a cell to replay it" }));
    }
    async function replay() {
      const [gap, rel, cut, lc] = picked;
      caption.textContent = t("Replaying {gap} m gap · {rel} m/s · cut-in at {cut} s · lane change {lc} s — {outcome}", {
        gap, rel, cut, lc, outcome: t(CATEGORY[picked[4]]?.[1] || picked[4]),
      });
      replaySlot.replaceChildren(element("p", { className: "muted", text: "Simulating…" }));
      try {
        const result = await post("/api/simulate", { gap_d: gap, rel_v: rel, cut_in_t: cut, lc_T: lc });
        const card = laneReplayCard({ title: "Reactive and CV Road Replay", replays: { picked: result }, presets: [["picked", "Selected case"]] });
        const r = result.systems.reactive.summary, c = result.systems.cv.summary;
        const verdict = (x) => x.collision ? t("contact at {t} s", { t: fmt(x.first_collision_t, 2) }) : t("no contact");
        const brake = (x) => x.brake_onset_t == null ? t("never brakes") : t("brakes at {t} s", { t: fmt(x.brake_onset_t, 1) });
        const gain = r.brake_onset_t != null && c.brake_onset_t != null ? r.brake_onset_t - c.brake_onset_t : null;
        replaySlot.replaceChildren(card, conclude(t("Reactive {rb}, {rv}; CV {cb}, {cv}.", { rb: brake(r), rv: verdict(r), cb: brake(c), cv: verdict(c) })
          + (gain > 0.05 ? " " + t("CV starts braking {g} s earlier.", { g: fmt(gain, 1) }) : "")));
      } catch (error) {
        replaySlot.replaceChildren(failed(error));
      }
    }
    const total = rows.length;
    const order = ["tie_safe", "predict_control_margin", "reactive_control_margin", "predict_safety", "reactive_safety", "tradeoff", "both_collision"];
    const stack = element("div", { className: "sc-stack" }, order.filter((k) => counts[k]).map((k) =>
      element("i", { style: `flex:${counts[k]};background:${CATEGORY[k][0]}`, title: `${t(CATEGORY[k][1])} · ${counts[k]}` })));
    root.replaceChildren(
      element("div", { className: "sc-landscape-left" }, [
        panel(t("All {count} synthetic cut-ins, Reactive vs CV", { count: total }),
          "Same road, same starting state; each cell compares how the two systems ended.", grids,
          conclude(t("Prediction only matters in a narrow band: small gaps and fast cut-ins. There CV alone avoids contact in {ps} cases, Reactive alone in {rs}; {bc} collide either way.", {
            ps: counts.predict_safety || 0, rs: counts.reactive_safety || 0, bc: counts.both_collision || 0 }))),
      ]),
      element("div", { className: "sc-landscape-right" }, [
        panel("Outcome share", null, stack, legendRow(order.filter((k) => counts[k]).map((k) => [CATEGORY[k][0], CATEGORY[k][1], counts[k]])),
          conclude(t("{n} of {total} ({p}) end the same for both systems: most cut-ins never need prediction.", {
            n: (counts.tie_safe || 0) + (counts.both_collision || 0), total, p: pct(((counts.tie_safe || 0) + (counts.both_collision || 0)) / total) }))),
        caption, replaySlot,
      ]),
    );
    draw();
    replay();
  }).catch((error) => root.replaceChildren(failed(error)));
  return root;
}

/* ================= 03 · Trade-off and failure boundary (exp02 + exp03) ================= */
const OUTCOME = {
  benign: ["#d9dee3", "No braking needed"], avoided: ["#1a7f37", "Collision avoided"],
  collision: ["#c9302c", "Collision"], late: ["#e08a2c", "Late contact"],
};

function tradeoffPlot(rows) {
  const holder = element("div", { className: "sc-plot" });
  const systems = [...new Set(rows.map((r) => r.system))];
  const draw = () => {
    const box = holder.getBoundingClientRect();
    const W = Math.max(360, box.width), H = Math.max(260, box.height || W * .7);
    const pad = { l: 56, r: 24, t: 14, b: 48 };
    const xMax = Math.max(0.1, ...rows.map((r) => r.false_brake_rate)) * 1.15, yMax = Math.min(1, Math.max(...rows.map((r) => r.collision_rate)) * 1.1);
    const x = (v) => pad.l + v / xMax * (W - pad.l - pad.r), y = (v) => H - pad.b - v / yMax * (H - pad.t - pad.b);
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": t("Collision rate against false-braking rate for each system and TTC threshold") });
    const ticks = (max) => { const step = max > .4 ? .1 : max > .2 ? .05 : .02; return Array.from({ length: Math.floor(max / step) + 1 }, (_, i) => i * step); };
    for (const v of ticks(yMax)) {
      root.append(svg("line", { x1: pad.l, x2: W - pad.r, y1: y(v), y2: y(v), class: "grid-line" }));
      root.append(svg("text", { x: pad.l - 8, y: y(v) + 4, "text-anchor": "end", class: "axis-text" }, pct(v)));
    }
    for (const v of ticks(xMax)) root.append(svg("text", { x: x(v), y: H - pad.b + 18, "text-anchor": "middle", class: "axis-text" }, pct(v)));
    root.append(svg("text", { x: (pad.l + W - pad.r) / 2, y: H - 8, "text-anchor": "middle", class: "axis-title" }, t("False-braking rate on benign scenarios")));
    root.append(svg("text", { x: 14, y: (H - pad.b + pad.t) / 2, "text-anchor": "middle", class: "axis-title", transform: `rotate(-90 14 ${(H - pad.b + pad.t) / 2})` }, t("Collision rate on hazardous scenarios")));
    root.append(svg("text", { x: W - pad.r, y: pad.t + 12, "text-anchor": "end", class: "sc-better" }, t("lower-left is better")));
    for (const system of systems) {
      const pts = rows.filter((r) => r.system === system).sort((a, b) => a.threshold - b.threshold);
      const color = ENTITY_COLORS[system] || "#57606a";
      root.append(svg("polyline", { points: pts.map((r) => `${x(r.false_brake_rate)},${y(r.collision_rate)}`).join(" "), fill: "none", stroke: color, "stroke-width": 2.2, opacity: .75 }));
      pts.forEach((r, i) => {
        const dot = svg("circle", { cx: x(r.false_brake_rate), cy: y(r.collision_rate), r: 5, fill: color, stroke: "#fff", "stroke-width": 1.5 });
        dot.append(svg("title", {}, `${label(system)} · TTC ${r.threshold} s · ${t("collision")} ${pct(r.collision_rate, 1)} · ${t("false braking")} ${pct(r.false_brake_rate, 1)}`));
        root.append(dot);
        if (system === "cv" && (i === 0 || i === pts.length - 1)) root.append(svg("text", { x: x(r.false_brake_rate) + 9, y: y(r.collision_rate) + 4, class: "point-note" }, `TTC ${r.threshold} s`));
      });
    }
    holder.replaceChildren(root);
  };
  new ResizeObserver(draw).observe(holder);
  requestAnimationFrame(draw);
  return holder;
}

export function tradeoffSlide() {
  const root = element("div", { className: "sc-two" }, [element("p", { className: "loading", text: "Loading recorded results…" })]);
  showcaseData().then(({ exp02, exp03 }) => {
    const thresholds = exp03.thresholds;
    // Rows where every system needs no braking at every threshold carry no information; drop them.
    const hazardRows = exp03.axes.rel_v.filter((r) => Object.values(exp03.cells).some((cells) => cells.some(([, rv, o]) => rv === r && o !== "benign")));
    let threshold = thresholds.includes(2) ? 2 : thresholds[0];
    const maps = element("div", { className: "sc-maps" });
    const mapNote = element("div");
    const picker = element("div", { className: "sc-chips", role: "group", "aria-label": t("TTC threshold") });
    function draw() {
      for (const button of picker.children) button.setAttribute("aria-pressed", String(Number(button.dataset.value) === threshold));
      const rate = (system) => {
        const o = exp03.cells[`${system}|${threshold}`].map((cell) => cell[2]).filter((x) => x !== "benign");
        return o.filter((x) => x === "collision" || x === "late").length / Math.max(1, o.length);
      };
      const parts = exp03.systems.map((sys) => `${label(sys)} ${pct(rate(sys))}`).join(" · ");
      mapNote.replaceChildren(conclude(t("At TTC {th} s, hazardous cells that still collide: {parts}. Even the Oracle collides where the gap is too short to stop.", { th: threshold, parts })));
      maps.replaceChildren(...exp03.systems.map((system) => {
        const cells = new Map(exp03.cells[`${system}|${threshold}`].map(([g, r, o]) => [`${g}|${r}`, o]));
        const hazardous = [...cells.values()].filter((o) => o !== "benign");
        const collided = hazardous.filter((o) => o === "collision" || o === "late").length;
        return element("figure", { style: `--series:${ENTITY_COLORS[system] || "#57606a"}` }, [
          element("figcaption", {}, [element("strong", { text: label(system) }), element("span", { text: t("{rate} collide", { rate: pct(collided / Math.max(1, hazardous.length)) }) })]),
          heatGrid({ xs: exp03.axes.gap_d, ys: hazardRows, compact: true,
            cell: (g, r) => { const o = cells.get(`${g}|${r}`); return o ? { color: OUTCOME[o][0], title: `${g} m · ${r} m/s · ${t(OUTCOME[o][1])}` } : null; } }),
        ]);
      }));
    }
    for (const value of thresholds) {
      const button = element("button", { type: "button", text: `${value} s`, "data-value": String(value) });
      button.addEventListener("click", () => { threshold = value; draw(); });
      picker.append(button);
    }
    root.replaceChildren(
      panel(t("Earlier braking trades collisions for false brakes · {n} scenarios", { n: exp02.n_scenarios }),
        t("Each line is one system; dots run from TTC threshold {lo} s to {hi} s. {dangerous} hazardous, {benign} benign scenarios.", {
          lo: Math.min(...exp02.tradeoff.map((r) => r.threshold)), hi: Math.max(...exp02.tradeoff.map((r) => r.threshold)),
          dangerous: exp02.n_dangerous, benign: exp02.n_benign,
        }), legendRow([...new Set(exp02.tradeoff.map((r) => r.system))].map((sys) => [ENTITY_COLORS[sys] || "#57606a", label(sys)])), tradeoffPlot(exp02.tradeoff),
        (() => {
          const at = (sys, th) => exp02.tradeoff.find((r) => r.system === sys && r.threshold === th);
          const th = exp02.tradeoff.some((r) => r.threshold === 2) ? 2 : exp02.tradeoff[0].threshold;
          const r = at("reactive", th), c = at("cv", th);
          return conclude(t("At TTC {th} s, CV cuts collisions from {rc} (Reactive) to {cc}, at the cost of {cf} false brakes. No threshold gets both to zero.", {
            th, rc: pct(r.collision_rate), cc: pct(c.collision_rate), cf: pct(c.false_brake_rate) }));
        })()),
      panel("Where each system still collides", "Initial gap (x, m) against relative speed (y, m/s) on the cut-in grid. Pick a TTC threshold:",
        picker, maps, legendRow(Object.values(OUTCOME).map(([c, n]) => [c, n])), mapNote),
    );
    draw();
  }).catch((error) => root.replaceChildren(failed(error)));
  return root;
}

/* ================= 04 · Lead time and why CV is not enough ================= */
function histogram(values, { bins, color }) {
  const counts = bins.slice(0, -1).map((lo, i) => values.filter((v) => v >= lo - 1e-9 && v < bins[i + 1] - 1e-9).length);
  const max = Math.max(1, ...counts);
  return element("div", { className: "sc-hist" }, counts.map((n, i) =>
    element("i", { style: `height:${(n / max) * 100}%;background:${color}`, title: `${fmt(bins[i])}–${fmt(bins[i + 1])} s · ${n}` })));
}

export function leadSlide() {
  const root = element("div", { className: "sc-two" }, [element("p", { className: "loading", text: "Loading recorded results…" })]);
  showcaseData().then(({ exp05, cv_horizon: horizon }) => {
    const bins = Array.from({ length: 18 }, (_, i) => -0.25 + i * 0.1);
    const status = (system, key) => exp05.counts.find((c) => c.system === system && c.brake_status === key)?.n ?? 0;
    const lead = element("div", { className: "sc-lead" }, exp05.systems.map((system) => {
      const values = exp05.lead[system];
      const earlier = values.filter((v) => v > 1e-9);
      return element("div", { className: "sc-lead-row", style: `--series:${ENTITY_COLORS[system]}` }, [
        element("strong", { text: label(system) }),
        histogram(values.map((v) => Math.min(v, 1.44)), { bins, color: ENTITY_COLORS[system] }),
        element("dl", {}, [
          element("div", {}, [element("dt", { text: "Brakes earlier" }), element("dd", { text: `${earlier.length} / ${values.length}` })]),
          element("div", {}, [element("dt", { text: "Median lead when earlier" }), element("dd", { text: `${fmt(exp05.median_when_earlier[system], 1)} s` })]),
          element("div", {}, [element("dt", { text: "Only prediction brakes" }), element("dd", { text: String(status(system, "predictive_only")) })]),
        ]),
      ]);
    }));
    const axis = element("div", { className: "sc-hist-axis" }, [0, 0.5, 1].map((v) => element("span", { text: `${v} s`, style: `left:${(v + 0.25) / 1.7 * 100}%` })));
    const rows = [];
    horizon.lookahead.forEach((s, i) => {
      rows.push({ x: s, y: horizon.models.cv.mean[i], group: "cv" });
      rows.push({ x: s, y: horizon.models.cv.p90[i], group: "cv_p90" });
      if (horizon.models.nn_waymo) rows.push({ x: s, y: horizon.models.nn_waymo.mean[i], group: "nn_waymo" });
    });
    root.replaceChildren(
      panel(t("CV brakes earlier in {n} of the {total} cut-ins where both systems brake", { n: exp05.lead[exp05.systems[0]].filter((v) => v > 1e-9).length, total: exp05.lead[exp05.systems[0]].length }),
        t("Lead time = Reactive first brake − predictive first brake, TTC threshold {threshold} s. The rest brake at the same moment.", { threshold: exp05.threshold_s }),
        lead, axis,
        conclude(t("When CV brakes earlier it is by about {m} s, roughly {d} m of extra stopping room at 15 m/s; in most cut-ins both brake at the same moment.", {
          m: fmt(exp05.median_when_earlier.cv, 1), d: fmt(15 * exp05.median_when_earlier.cv, 0) }))),
      element("div", { className: "sc-stack-col" }, [
        chart({
          title: t("…but constant velocity drifts on real cut-ins"),
          note: t("Position error against look-ahead on {clips} recorded Waymo cut-ins ({windows} forecasts). The trained model is shown for comparison.", { clips: horizon.clips, windows: horizon.windows }),
          rows, view: "line", xLabel: "Look-ahead (s)", yLabel: "Position error (m)",
          refs: [{ y: 1.75, label: t("half a lane · 1.75 m"), color: "#c9302c" }],
        }),
        element("p", { className: "callout", text: t("At 3 s the CV forecast is off by {mean} m on average and {p90} m in the worst tenth — that is why we train a model on real traffic.", {
          mean: fmt(horizon.models.cv.mean.at(-1), 2), p90: fmt(horizon.models.cv.p90.at(-1), 2),
        }) }),
      ]),
    );
  }).catch((error) => root.replaceChildren(failed(error)));
  return root;
}

/* ================= 05 · Training data and pipeline ================= */
export function pipelineSlide() {
  const root = element("div", { className: "sc-pipeline" }, [element("p", { className: "loading", text: "Loading model card…" })]);
  modelCard().then((card) => {
    const w = card.waymo;
    if (!w) { root.replaceChildren(element("p", { className: "empty panel", text: "The recorded Waymo scaling study (artifacts/waymo_scaling_million) is not in this checkout." })); return; }
    const steps = [
      ["1", "Waymo Open Motion Dataset", t("WOMD v1.2 training split · {gb} GB processed from {shards} shards", { gb: w.processed_gb, shards: w.processed_shards })],
      ["2", "Cut windows", "10 history + 40 future frames at 10 Hz · stride 5 · ≤ 256 per scene"],
      ["3", "Keep the relevant vehicles", "non-ego vehicles within 80 m, ≤ 12 m from the ego road, heading within 45°, moved ≥ 1 m"],
      ["4", "Split by scene", t("80/20 by scene hash · frozen validation: {windows} windows from {scenes} scenes", { windows: w.validation_windows.toLocaleString(), scenes: w.validation_scenes })],
      ["5", "Train", t("{warm} epochs Smooth-L1, then {nll} epochs Gaussian NLL · batch {batch} · seeds {seeds}", {
        warm: w.protocol.epochs_warmup, nll: w.protocol.epochs_nll, batch: w.protocol.batch_size, seeds: w.protocol.seeds.join(" / "),
      })],
    ];
    if (card.ensemble) {
      const tr = card.ensemble.training;
      steps.push(["6", "Final ensemble", t("{m} networks on Waymo + LiDAR windows (75/25), fine-tuned {w} + {n} epochs from the previous round", { m: tr.members, w: tr.epochs_warmup, n: tr.epochs_nll })]);
    }
    const flow = element("ol", { className: "sc-flow" }, steps.map(([n, title, text]) =>
      element("li", {}, [element("span", { text: n }), element("strong", { text: title }), element("p", { text })])));
    // One training window on a timeline.
    const window = element("div", { className: "sc-window" }, [
      element("div", { className: "sc-window-bar" }, [
        ...Array.from({ length: 10 }, () => element("i", { className: "hist" })),
        element("b", { text: "t₀" }),
        ...Array.from({ length: 40 }, () => element("i", { className: "fut" })),
      ]),
      element("div", { className: "sc-window-key" }, [
        element("span", { className: "hist", text: "input · 1 s of history" }),
        element("span", { className: "fut", text: "target · 4 s future (x, y) every 0.1 s" }),
      ]),
    ]);
    const L = card.lidar?.dataset_run4, E = card.ensemble;
    let mix = null;
    if (L && E) {
      const sim = Object.values(L.simulator_by_kind_train).reduce((x, y) => x + y, 0);
      const parts = [
        ["Waymo · clean tracks (scene-safe)", E.dataset.sampled_waymo_train, ENTITY_COLORS.nn_waymo],
        ["WOMD · LiDAR tracks", L.womd_tfrecord.train_lidar_samples, "#9b2fae"],
        ["Simulator · LiDAR hard cases", sim, "#c98ad8"],
        ["highD · German highway", L.highd.train_samples, "#4a5562"],
        ["WOMD · clean tracks (LiDAR set)", L.womd_tfrecord.train_clean_samples, "#7fc8b6"],
      ];
      mix = panel(t("Final ensemble: {n} training windows", { n: E.training.n_train.toLocaleString() }),
        t("75% Waymo, 25% LiDAR-domain windows; scenes are kept apart from validation. Ten networks, each with its own seed and bootstrap sample, trained on {gpu}.", { gpu: E.training.gpu }),
        element("div", { className: "sc-stack sc-stack-tall" }, parts.map(([name, n, color]) =>
          element("i", { style: `flex:${n};background:${color}`, title: `${t(name)} · ${n.toLocaleString()}` }))),
        legendRow(parts.map(([name, n, color]) => [color, name, n.toLocaleString()])),
        conclude("One model for both worlds: clean recorded traffic and noisy LiDAR tracks."));
    }
    root.replaceChildren(
      panel("From raw logs to a training set", null, flow),
      element("div", { className: "sc-stack-col" }, [
        kpis([
          [w.training_pool_windows.toLocaleString(), "Waymo windows · scaling study", ENTITY_COLORS.nn_waymo],
          [w.scaling.at(-1).scene_count.toLocaleString(), "Waymo scenes", ENTITY_COLORS.nn_waymo],
          ...(E ? [[E.training.n_train.toLocaleString(), "final ensemble training windows", ENTITY_COLORS.ensemble]] : []),
          [w.validation_windows.toLocaleString(), "frozen validation windows"],
        ]),
        panel("What one sample looks like", null, window),
        ...(mix ? [mix] : []),
      ]),
    );
  }).catch((error) => root.replaceChildren(failed(error)));
  return root;
}

/* ================= 07 · Scaling ================= */
export function scalingSlide() {
  const root = element("div", { className: "sc-scaling" }, [element("p", { className: "loading", text: "Loading model card…" })]);
  modelCard().then((card) => {
    const w = card.waymo;
    if (!w) { root.replaceChildren(element("p", { className: "empty panel", text: "The recorded Waymo scaling study (artifacts/waymo_scaling_million) is not in this checkout." })); return; }
    const common = { view: "line", xLabel: "Training windows (log scale)", xTicks: [3, 4, 5, 6], xFormat: (v) => nLabel(10 ** v) };
    const rows = (key, fmtv) => w.scaling.map((s) => ({ x: Math.log10(s.n_train), y: s[key].mean, group: "nn_waymo",
      detail: `${nLabel(s.n_train)} · ${fmtv(s[key].mean)} ± ${fmtv(s[key].std)}` }));
    const cv = card.baselines.cv_ade_4s, synth = card.baselines.synthetic_nn_ade_4s, top = w.scaling.at(-1);
    root.replaceChildren(
      element("div", { className: "sc-stack-col" }, [chart({ ...common, title: t("4 s ADE: {value} m at 1M windows, {gain}% below CV", { value: fmt(top.val_ade_4s.mean, 2), gain: Math.round((1 - top.val_ade_4s.mean / cv) * 100) }),
        note: t("Mean of {seeds} seeds on {windows} frozen validation windows; seed SD ≤ {sd} m.", { seeds: top.seeds, windows: w.validation_windows.toLocaleString(), sd: fmt(Math.max(...w.scaling.map((s) => s.val_ade_4s.std)), 2) }),
        yLabel: "ADE over 4 s (m)", yDomain: [0, 2.75], rows: rows("val_ade_4s", (v) => `${fmt(v, 3)} m`),
        refs: [{ y: cv, label: t("Constant velocity {value} m", { value: fmt(cv, 2) }), color: ENTITY_COLORS.cv },
          { y: synth, label: t("NN trained on synthetic data {value} m", { value: fmt(synth, 2) }), color: ENTITY_COLORS.nn }] }),
        conclude(t("Every 10× more real data still lowers the error, with no plateau yet at 1M windows: {a} m → {b} m.", { a: fmt(w.scaling[0].val_ade_4s.mean, 2), b: fmt(top.val_ade_4s.mean, 2) }))]),
      card.ensemble ? (() => {
        const E = card.ensemble, run4 = card.lidar?.open_loop_ablation.at(-1);
        const rows = [
          ...(run4 ? [["LiDAR single (Run 4)", null, run4.val_ade_2s, run4.val_ade_4s, false]] : []),
          ...E.rounds.map((r, i) => [t("Ensemble {mix}", { mix: r.label }) + (i === E.rounds.length - 1 ? ` · ${t("final")}` : ""), r.waymo_ade_4s, r.lidar_ade_2s, r.lidar_ade_4s, i === E.rounds.length - 1]),
        ];
        const table = element("table", { className: "sc-runs" }, [
          element("thead", {}, [element("tr", {}, ["Model", "Waymo 4 s ADE", "LiDAR 2 s ADE", "LiDAR 4 s ADE"].map((h) => element("th", { text: h })))]),
          element("tbody", {}, rows.map(([name, w4, l2, l4, final]) => element("tr", { className: final ? "final" : "" }, [
            element("td", { text: name }), element("td", { text: w4 == null ? "—" : `${fmt(w4, 3)} m` }),
            element("td", { text: `${fmt(l2, 3)} m` }), element("td", { text: `${fmt(l4, 3)} m` }),
          ]))),
        ]);
        const limit = E.acceptance.waymo_ade_4s_limit;
        return element("div", { className: "sc-stack-col" }, [
          panel("From one LiDAR network to the final ensemble", t("Waymo/LiDAR = training mix. Waymo: {w} frozen windows · LiDAR: {l} validation windows.", {
            w: E.open_loop.waymo.n.toLocaleString(), l: E.open_loop.lidar.n.toLocaleString() }), table),
          chart({ title: t("Frozen Waymo validation, 4 s ADE: final ensemble {v} m", { v: fmt(E.open_loop.waymo.ade_4s, 3) }),
            note: t("Dashed line: acceptance gate {g} m. The ensemble passes it and stays as accurate as the LiDAR network on LiDAR tracks.", { g: fmt(limit, 3) }),
            view: "bar", yLabel: "4 s ADE (m)", xLabel: "",
            rows: [["cv", card.baselines.cv_ade_4s], ["nn_waymo", w.selected.validation_ade_4s], ["ensemble", E.open_loop.waymo.ade_4s]].map(([g, y]) => ({ x: g, y, group: g })),
            refs: [{ y: limit, label: "", color: "#57606a" }] }),
        ]);
      })() : element("div", { className: "sc-stack-col" }, [
        chart({ ...common, title: "Final-point error after 4 s", yLabel: "FDE (m)", yDomain: [0, 5], rows: rows("val_fde_4s", (v) => `${fmt(v, 2)} m`) }),
        chart({ ...common, title: "Uncertainty quality (NLL, lower is better)", yLabel: "NLL", yDomain: [0, 3], rows: rows("val_nll", (v) => fmt(v, 2)) }),
      ]),
    );
  }).catch((error) => root.replaceChildren(failed(error)));
  return root;
}

/* ================= 09 · Uncertainty σ ================= */
const MAX_SIDE_PAD = 1.5; // m per side, as in pbs.risk.assessors
const K_CHOICES = [0, 0.5, 1, 2];

export function sigmaSlide() {
  const S = { data: null, model: "ensemble", i: 0, f: 0, k: 1, part: "epistemic", playing: false, cam: null };
  const canvas = element("canvas", { className: "sc-sigma-canvas", "aria-label": "Forecast with σ ellipses and the inflated collision footprints" });
  const play = element("button", { type: "button", className: "primary play", text: "Play" });
  const clock = element("output", { className: "timecode" });
  const kChips = element("div", { className: "sc-chips sc-chips-dark", role: "group", "aria-label": "UA scale k" });
  const partChips = element("div", { className: "sc-chips sc-chips-dark", role: "group", "aria-label": "Which σ" });
  const readout = element("div", { className: "sc-sigma-readout" });
  const calib = element("div", { className: "sc-calib" });
  const root = element("div", { className: "sc-sigma" }, [
    element("div", { className: "sc-sigma-stage" }, [canvas, element("div", { className: "sc-sigma-controls" }, [
      play, clock, partChips, element("span", { className: "sc-k-label", text: "σ scale k" }), kChips,
    ])]),
    element("aside", { className: "sc-stack-col" }, [
      panel("How NN-UA uses σ", null, element("ol", { className: "sc-steps" }, [
        element("li", { text: "Ten networks each predict a path and their own σ for every 0.1 s." }),
        element("li", { text: "Epistemic σ = how much the ten paths disagree (the model does not know); total σ also adds each network's own σ (traffic is random)." }),
        element("li", { text: "NN-UA grows the other car's footprint by 2·min(k·σ, 1.5 m) in each direction, so the swept TTC brakes earlier when σ is large." }),
      ]), readout),
      calib,
    ]),
  ]);
  for (const [key, text] of [["epistemic", "Epistemic σ"], ["total", "Total σ"]]) {
    const button = element("button", { type: "button", text, "data-part": key });
    button.addEventListener("click", () => { S.part = key; draw(); });
    partChips.append(button);
  }
  for (const k of K_CHOICES) {
    const button = element("button", { type: "button", text: `k = ${k}`, "data-k": String(k) });
    button.addEventListener("click", () => { S.k = k; draw(); });
    kChips.append(button);
  }
  function draw() {
    for (const b of kChips.children) b.setAttribute("aria-pressed", String(Number(b.dataset.k) === S.k));
    for (const b of partChips.children) b.setAttribute("aria-pressed", String(b.dataset.part === S.part));
    const d = S.data; if (!d || !root.isConnected) return;
    const steps = d.agents[0].steps, step = steps[S.i], next = steps[Math.min(S.i + 1, steps.length - 1)], f = next === step ? 0 : S.f;
    const mix = (a, b) => a.map((p, k) => b[k] ? p.map((v, j) => v + (b[k][j] - v) * f) : p);
    const e = step.models[S.model], en = next.models[S.model], mean = mix(e.mean, en.mean), totals = mix(e.std, en.std);
    const epist = e.std_epistemic ? mix(e.std_epistemic, en.std_epistemic) : totals;
    const stds = S.part === "epistemic" ? epist : totals;
    play.textContent = t(S.playing ? "Pause" : S.i >= steps.length - 1 ? "Replay" : "Play");
    clock.textContent = `${fmt(step.t + f * d.dt, 1)} / ${fmt(steps.at(-1).t, 1)} s`;
    const [c, w, h] = context(canvas); if (!w || !h) return;
    const origin = step.history.at(-1).map((v, j) => v + (next.history.at(-1)[j] - v) * f);
    const scale = Math.min(w / S.cam.width, h / S.cam.height);
    const v = view(w, h, origin[0] + S.cam.dx, S.cam.cy, scale);
    road(c, v, { lines: d.lane_lines.map((y) => [[v.cx - 400, y], [v.cx + 400, y]]), lane: d.lane_width, mapped: false });
    if (step.truth.length) forecast(c, v, origin, mix(step.truth, next.truth), "#e9eef2", { dash: [7, 6], width: 2, alpha: .8, dot: 3 });
    const color = ROAD_COLORS[S.model];
    for (const k of [9, 19, 29]) {
      const at = mean[k]; if (!at) continue;
      const prev = mean[k - 1], heading = Math.atan2(at[1] - prev[1], at[0] - prev[0]), std = stds[k];
      sigma(c, v, at, totals[k], heading, "rgba(233,238,242,.45)");
      sigma(c, v, at, epist[k], heading, color);
      footprint(c, v, at, heading, 4.8, 2.0, "rgba(233,238,242,.55)");
      const pl = 2 * Math.min(S.k * std[0], MAX_SIDE_PAD), pw = 2 * Math.min(S.k * std[1], MAX_SIDE_PAD);
      footprint(c, v, at, heading, 4.8 + pl, 2.0 + pw, color);
      const [px, py] = v.p(...at);
      c.font = "600 14px Inter, system-ui, sans-serif"; c.fillStyle = "#f3e1f8"; c.textAlign = "center";
      c.fillText(`${(k + 1) / 10} s`, px, py - (2 + pw) * scale / 2 - 8);
    }
    forecast(c, v, origin, mean, color, { width: 3.4 });
    const heading0 = Math.atan2(mean[2][1] - origin[1], mean[2][0] - origin[0]);
    car(c, v, ...origin, heading0, { color: "#a5b1bc", label: t("Target") });
    scaleBar(c, v);
    const std3 = stds[29];
    readout.replaceChildren(element("p", { text: t("At 3 s: total σ_lat {tl} m, epistemic σ_lat {el} m. Using {part} σ: footprint {L} × {W} m instead of 4.8 × 2.0 m (k = {k}).", {
      tl: fmt(totals[29][1], 2), el: fmt(epist[29][1], 2), part: t(S.part), k: fmt(S.k, 1),
      L: fmt(4.8 + 2 * Math.min(S.k * std3[0], MAX_SIDE_PAD), 1), W: fmt(2 + 2 * Math.min(S.k * std3[1], MAX_SIDE_PAD), 1),
    }) }));
  }
  function toggle() {
    if (!S.data) return;
    const steps = S.data.agents[0].steps;
    if (S.i >= steps.length - 1) { S.i = 0; S.f = 0; }
    S.playing = !S.playing;
    if (S.playing) requestAnimationFrame(tick);
    draw();
  }
  let last = null;
  function tick(stamp) {
    if (!S.playing || !root.isConnected) { last = null; return; }
    const steps = S.data.agents[0].steps;
    if (last != null) {
      S.f += Math.min(0.1, (stamp - last) / 1000) / S.data.dt;
      while (S.f >= 1) { S.f -= 1; S.i += 1; }
      if (S.i >= steps.length - 1) { S.i = steps.length - 1; S.f = 0; S.playing = false; }
      draw();
    }
    last = stamp;
    if (S.playing) requestAnimationFrame(tick);
  }
  play.addEventListener("click", toggle);
  const keys = (event) => {
    if (!root.isConnected) { document.removeEventListener("keydown", keys); return; }
    if (event.key === " " && !event.target.closest?.("input,select,textarea,button")) { event.preventDefault(); toggle(); }
  };
  document.addEventListener("keydown", keys);
  new ResizeObserver(draw).observe(canvas);
  modelCard().then(async (card) => {
    const scene = Object.keys(card.scenes).find((k) => /hazardous/.test(card.scenes[k])) || Object.keys(card.scenes)[0];
    S.data = await post("/api/forecast", { scene_id: scene });
    if (!S.data.models.includes(S.model)) S.model = S.data.models.includes("nn_lidar") ? "nn_lidar" : "nn";
    const steps = S.data.agents[0].steps;
    let ahead = 18, ymin = Infinity, ymax = -Infinity;
    for (const st of steps) {
      const [ox, oy] = st.history.at(-1);
      for (const [x, y] of st.models[S.model].mean) { ahead = Math.max(ahead, Math.min(x - ox, 55)); ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); }
      ymin = Math.min(ymin, oy); ymax = Math.max(ymax, oy);
    }
    S.cam = { dx: (ahead - 8) / 2, width: ahead + 16, cy: (ymin + ymax) / 2, height: Math.max(11, Math.min(26, ymax - ymin + 9)) };
    draw();
    toggle(); // starts playing on arrival
    const E = card.ensemble;
    if (E?.stress.length) {
      const get = (variant) => E.stress.find((r) => r.family === "stress_partial_occlusion" && r.variant === variant);
      const rows = [["cv", "cv"], ["nn_lidar_ua", "nn_lidar_ua05"], ["ensemble_total", "merged_total_k10"], ["ensemble_ua", "merged_k10"]]
        .filter(([, v]) => get(v)).map(([g, v]) => ({ x: t({ cv: "CV", nn_lidar_ua: "LiDAR single", ensemble_total: "Ensemble · total σ", ensemble_ua: "Ensemble · disagreement" }[g]), y: Math.round(100 * get(v).phantom_or_brake_rate), group: g }));
      calib.replaceChildren(chart({
        title: "Braking beside a half-hidden car (no real danger)", view: "bar", percent: true, xLabel: "", yLabel: "Runs that brake", yDomain: [0, 100], rows,
      }), conclude(t("Padding with member disagreement instead of total σ cuts these phantom brakes from {a} to {b}, with no front collisions in any stress test.", {
        a: pct(get("merged_total_k10").phantom_or_brake_rate), b: pct(get("merged_k10").phantom_or_brake_rate),
      })));
    }
  }).catch((error) => readout.replaceChildren(failed(error)));
  return root;
}

/* ================= 10 · Live closed loop (also reused by the LiDAR slide) ================= */
const isBrake = (a) => ["brake", "soft_brake", "hard_brake"].includes(a);
const sample = (ts, vs, x) => {
  let lo = 0, hi = ts.length - 1;
  if (x <= ts[0]) return vs[0];
  if (x >= ts[hi]) return vs[hi];
  while (lo + 1 < hi) { const m = (lo + hi) >> 1; if (ts[m] <= x) lo = m; else hi = m; }
  return vs[lo] + (vs[hi] - vs[lo]) * (x - ts[lo]) / (ts[hi] - ts[lo] || 1);
};
const at = (track, x) => [sample(track.t, track.x, x), sample(track.t, track.y, x)];

const SCENE_GROUPS = [
  ["Synthetic", [["preset|standard", "Standard cut-in"], ["preset|tight_slow", "5 m gap · slow merge"], ["preset|tight_fast", "5 m gap · faster merge"], ["preset|faster", "Faster cutter · benign"]]],
  ["Waymo recorded", [["scene|waymo_close", "Close cut-in"], ["scene|waymo_merge", "Adjacent merge"], ["scene|waymo_turn", "Intersection turn"]]],
  ["LiDAR occlusion", [["scene|occluded_cut_in", "Occluded cut-in"], ["scene|adjacent_partial_occlusion", "Half-hidden neighbour"]]],
];
const LOOP_MODELS = [["ensemble_ua", "NN-UA · final ensemble"], ["ensemble", "NN · final ensemble"], ["nn_lidar_ua", "NN-UA · LiDAR single"], ["nn_waymo_ua", "NN-UA · Waymo 1M"]];

function chipGroup(label, items, value, onPick, { cls = "" } = {}) {
  const box = element("div", { className: `sc-chipset ${cls}`, role: "group", "aria-label": t(label) }, [element("span", { className: "sc-chipset-label", text: label })]);
  const buttons = items.map(([key, text, disabled]) => {
    const b = element("button", { type: "button", text, "data-key": key, "aria-pressed": String(key === value) });
    if (disabled) b.disabled = true;
    b.addEventListener("click", () => { for (const x of buttons) x.setAttribute("aria-pressed", String(x === b)); onPick(key); });
    return b;
  });
  box.append(...buttons);
  return box;
}

/** rows: fixed systems shown above the chosen model; models: chip list (or null to hide). */
function loopView({ rows = ["reactive", "cv"], models = LOOP_MODELS, model = "ensemble_ua", input = "trajectory", inputs = true,
  groups = SCENE_GROUPS, scene = "preset|tight_fast", lidarLayer = false, speed = true } = {}) {
  const S = { rows: null, time: 0, playing: false, loading: false, events: [], scene, model, input, token: 0 };
  const showForecast = element("input", { type: "checkbox", checked: "" });
  const showScan = element("input", { type: "checkbox" });
  const follower = element("input", { type: "checkbox" });
  showScan.checked = lidarLayer;
  const lanes = element("div", { className: "sc-lanes" });
  const speedSlot = element("div", { className: "sc-speed" });
  const eventLine = element("p", { className: "sc-event", role: "status" });
  const play = element("button", { type: "button", className: "primary play", text: "Play" });
  const slider = element("input", { type: "range", min: "0", max: "10", step: "0.01", value: "0", "aria-label": "Simulation time" });
  const clock = element("output", { className: "timecode" });
  const pauseEvents = element("input", { type: "checkbox", checked: "" });
  const sceneBar = element("div", { className: "sc-scenes" }, groups.map(([title, items]) =>
    chipGroup(title, items, S.scene, (key) => {
      S.scene = key;
      for (const b of sceneBar.querySelectorAll("button[data-key]")) b.setAttribute("aria-pressed", String(b.dataset.key === key));
      load();
    })));
  const options = element("div", { className: "sc-loop-options" }, [
    ...(models ? [chipGroup("Model", models, S.model, (key) => { S.model = key; load(); })] : []),
    ...(inputs ? [chipGroup("Perception", [["trajectory", "Perfect tracks"], ["lidar", "2D LiDAR"]], S.input, (key) => { S.input = key; showScan.checked = key === "lidar"; load(); })] : []),
    element("label", { className: "check-field" }, [showForecast, element("span", { text: "Forecasts" })]),
    element("label", { className: "check-field" }, [showScan, element("span", { text: "LiDAR points" })]),
    element("label", { className: "check-field" }, [follower, element("span", { text: "Car behind" })]),
    element("label", { className: "check-field" }, [pauseEvents, element("span", { text: "Pause at events" })]),
  ]);
  follower.addEventListener("change", () => load());
  const root = element("div", { className: "sc-loop" }, [
    sceneBar, options, lanes,
    speed ? element("div", { className: "sc-loop-bottom" }, [speedSlot, eventLine]) : eventLine,
    element("div", { className: "forecast-transport playback-controls" }, [play, slider, clock]),
  ]);

  async function load() {
    const token = ++S.token;
    S.loading = true; S.playing = false;
    eventLine.textContent = t("Simulating…");
    const [kind, key] = S.scene.split("|");
    const systems = [...rows, ...(models ? [S.model] : [])];
    const base = { left_input: S.input, right_input: S.input, policy: "staged", vehicle_width: 2, noise_level: "none",
      ...(follower.checked ? { follower: { init_rear_gap: 9.5, reaction_time: 1.1 } } : {}) };
    const sceneParams = kind === "preset" ? { scene_id: "synthetic", ...S.config.presets[key].params } : { scene_id: key };
    try {
      const pairs = [];
      for (let i = 0; i < systems.length; i += 2) pairs.push([systems[i], systems[i + 1] || systems[i]]);
      const results = await Promise.all(pairs.map(([l, r]) => post("/api/simulate", { ...base, ...sceneParams, left_system: l, right_system: r })));
      if (token !== S.token) return;
      const a = results[0];
      S.rows = systems.map((sys, i) => {
        const panel = results[i >> 1].panels[i % 2 ? "right" : "left"];
        return { ...panel, key: sys, label: sys === "cv" ? "CV" : panel.label };
      });
      // With a car behind, contact can come from either bumper (as in the demo replay).
      for (const side of S.rows) if (side.follower) {
        side.first_collision_t = side.follower.contact_t;
        side.contactKind = side.follower.contact_kinds?.includes("rear") ? (side.follower.contact_kinds.length > 1 ? "front + rear" : "rear") : "front";
      }
      Object.assign(S, { t: a.t, dt: a.fixed.dt, duration: a.fixed.duration, agents: a.agents, lane: a.lane_width, road: a.road_lines, source: a.source, fixed: a.fixed, time: 0 });
      for (const side of S.rows) {
        side.frames = Array.from({ length: a.t.length }, () => []);
        for (const frame of side.trace) side.frames[Math.round(frame.t / a.fixed.dt)]?.push(frame);
      }
      S.events = S.rows.flatMap((side) => [
        side.summary.brake_onset_t != null && { t: side.summary.brake_onset_t, text: t("{system} first brakes", { system: t(side.label) }) },
        side.first_collision_t != null && { t: side.first_collision_t, text: t("{system} makes contact", { system: t(side.label) }) },
      ]).filter(Boolean).sort((p, q) => p.t - q.t);
      S.camera = camera();
      slider.max = String(S.duration);
      // A turn moves the cars across the frame: three side-by-side columns read better than rows.
      lanes.classList.toggle("columns", S.scene === "scene|waymo_turn");
      buildLanes();
      S.loading = false;
      S.playing = true; requestAnimationFrame(tick);
    } catch (error) {
      eventLine.textContent = error.message;
      S.loading = false;
    }
    update();
  }
  function camera() {
    let xmin = -8, xmax = 18, ymin = -2, ymax = 2;
    for (const side of S.rows) {
      const until = side.first_collision_t ?? S.duration;
      for (let k = 0; k < S.t.length && S.t[k] <= until; k += 2) for (const ag of S.agents) {
        const [x, y] = at(ag, S.t[k]), dx = x - side.x[k], dy = y - side.y[k];
        if (Math.hypot(dx, dy) > 45) continue;
        xmin = Math.min(xmin, dx - 3); xmax = Math.max(xmax, dx + 3); ymin = Math.min(ymin, dy - 2); ymax = Math.max(ymax, dy + 2);
      }
      if (side.follower) for (let k = 0; k < side.follower.t.length; k += 4) {
        const tk = side.follower.t[k]; if (tk > until) break;
        const [fx] = at(side.follower, tk), ex = sample(S.t, side.x, tk);
        xmin = Math.min(xmin, fx - ex - 4);
      }
    }
    return { dx: (xmin + xmax) / 2, dy: (ymin + ymax) / 2, width: xmax - xmin, height: ymax - ymin };
  }
  function buildLanes() {
    lanes.replaceChildren(...S.rows.map((side) => {
      const color = ENTITY_COLORS[side.key] || ENTITY_COLORS.nn_waymo;
      side.dom = {
        state: element("span", { className: "state" }), v: element("strong"), ttc: element("strong"), brake: element("strong"),
        canvas: element("canvas", { "aria-label": t("{system} closed-loop road view", { system: t(side.label) }) }),
      };
      side.dom.row = element("div", { className: "sc-lane", style: `--c:${color}` }, [
        element("div", { className: "sc-lane-info" }, [element("h3", { text: t(side.label) }), side.dom.state,
          element("dl", {}, [
            element("div", {}, [element("dt", { text: "Speed" }), side.dom.v]),
            element("div", {}, [element("dt", { text: "TTC" }), side.dom.ttc]),
            element("div", {}, [element("dt", { text: "1st brake" }), side.dom.brake]),
          ])]),
        element("div", { className: "sc-lane-canvas" }, [side.dom.canvas]),
      ]);
      return side.dom.row;
    }));
  }
  function update() {
    if (!S.rows || !root.isConnected) return;
    play.textContent = t(S.playing ? "Pause" : S.time >= S.duration ? "Replay" : "Play");
    slider.value = String(S.time);
    clock.textContent = `${S.time.toFixed(2)} / ${S.duration.toFixed(1)} s`;
    for (const side of S.rows) drawLane(side);
    const now = [...S.events].reverse().find((e) => e.t <= S.time + 1e-8), next = S.events.find((e) => e.t > S.time + 1e-8);
    eventLine.textContent = now ? `${now.t.toFixed(2)} s — ${now.text}` + (next ? ` · ${t("next")}: ${next.t.toFixed(2)} s` : "")
      : next ? t("Next: {time} s · {text}", { time: next.t.toFixed(2), text: next.text }) : t("No braking or contact in this run.");
    if (speed) speedChart();
  }
  function drawScanLayer(c, v, scan) {
    c.save();
    c.fillStyle = "#70ffbb";
    for (const [x, y] of scan.points) { const [px, py] = v.p(x, y); c.fillRect(px - 1.8, py - 1.8, 3.6, 3.6); }
    c.strokeStyle = "#54e4ff"; c.lineWidth = 1.6;
    for (const box of scan.detections) {
      const [px, py] = v.p(...box.center);
      c.save(); c.translate(px, py); c.rotate(-box.heading);
      c.strokeRect(-box.length * v.s / 2, -box.width * v.s / 2, box.length * v.s, box.width * v.s); c.restore();
    }
    c.restore();
  }
  function drawLane(side) {
    const contact = side.first_collision_t, hit = contact != null && S.time >= contact;
    const time = hit ? contact : Math.min(S.time, S.duration);
    const pos = Math.min(time / S.dt, S.t.length - 1), j = Math.floor(pos + 1e-8), f = pos - j, n = Math.min(j + 1, S.t.length - 1);
    const ex = side.x[j] + (side.x[n] - side.x[j]) * f, ey = side.y[j] + (side.y[n] - side.y[j]) * f;
    const action = side.action[Math.min(j, side.action.length - 1)], done = j >= side.executed_steps;
    side.dom.state.className = "state " + (hit ? "contact" : done ? "clear" : action);
    side.dom.state.textContent = hit ? `✕ ${side.contactKind && side.contactKind !== "front" ? t("Rear-end") : t("Contact")} ${contact.toFixed(2)} s` : done ? (side.summary.collision ? t("Contact") : `✓ ${t("No contact")}`) : t(action.replaceAll("_", " "));
    side.dom.v.textContent = `${fmt(sample(S.t, side.v, time), 1)} m/s`;
    side.dom.ttc.textContent = side.ttc[j] == null ? "—" : `${fmt(side.ttc[j], 1)} s`;
    const onset = side.summary.brake_onset_t;
    side.dom.brake.textContent = onset != null && onset <= time + 1e-8 ? `${fmt(onset, 2)} s` : "—";
    side.dom.row.classList.toggle("contact", hit);
    const [c, w, h] = context(side.dom.canvas); if (!w || !h) return;
    const cam = S.camera, columns = lanes.classList.contains("columns");
    const s = columns ? Math.min(w / Math.max(cam.width + 6, 26), h / Math.max(cam.height + 10, 26))
      : Math.min(w / Math.max(cam.width + 10, 34), (h - 8) / Math.max(cam.height + 3, 9));
    const v = view(w, h, ex + cam.dx, ey + cam.dy, s);
    const mapped = S.source.road_kind === "recorded road markings";
    const lines = S.road?.length ? S.road : [-S.lane / 2, S.lane / 2, S.lane * 1.5].map((y) => [[v.cx - 400, y], [v.cx + 400, y]]);
    road(c, v, { lines, lane: S.lane, mapped });
    const color = ENTITY_COLORS[side.key] || ENTITY_COLORS.nn_waymo, light = ROAD_COLORS[side.key.replace("_ua", "")] || shade(color, .3);
    if (showForecast.checked) for (const frame of side.frames[j] || []) {
      if (!frame.predicted.length) continue;
      const start = [frame.observed.x.at(-1), frame.observed.y.at(-1)];
      if (frame.predicted_std) for (let k = 4; k < frame.predicted.length; k += 5) sigma(c, v, frame.predicted[k], frame.predicted_std[k], frame.observed.heading_last, light);
      for (const box of frame.forecast_boxes || []) footprint(c, v, frame.predicted[box.step - 1], box.heading, box.length, box.width, light);
      forecast(c, v, start, frame.predicted, light, { width: 3, dash: side.key === "cv" ? [2, 6] : [] });
    }
    const L = S.fixed.vehicle_length_m, W = S.fixed.vehicle_width_m;
    for (const ag of S.agents) car(c, v, ...at(ag, time), sample(ag.t, ag.heading, time), { color: "#8a96a2", length: L, width: W });
    const braking = !hit && !done && isBrake(action);
    if (side.follower) {
      const rt = Math.min(time, side.follower.t.at(-1)), rear = at(side.follower, rt);
      const ra = sample(side.follower.t, side.follower.a, rt);
      car(c, v, ...rear, sample(side.follower.t, side.follower.heading, rt), { color: "#8a6fb0", length: L, width: W, label: t("Behind"), brake: ra < -0.5 ? "hard" : "off" });
    }
    car(c, v, ex, ey, side.heading[j], { color: shade(color, -.1), length: L, width: W, label: t("Ego"), brake: braking ? (action === "soft_brake" ? "soft" : "hard") : "off" });
    if (showScan.checked && side.scans?.length) drawScanLayer(c, v, side.scans[Math.min(j, side.scans.length - 1)]);
    if (hit) {
      const near = S.agents.map((ag) => at(ag, contact)).sort((p, q) => Math.hypot(p[0] - ex, p[1] - ey) - Math.hypot(q[0] - ex, q[1] - ey))[0];
      if (near) burst(c, v, (ex + near[0]) / 2, (ey + near[1]) / 2);
    }
    scaleBar(c, v);
  }
  function speedChart() {
    const W = Math.max(300, speedSlot.clientWidth), H = Math.max(70, speedSlot.clientHeight);
    const fs = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
    const pad = { l: 3.4 * fs, r: 12, t: 10, b: 1.7 * fs }, vmax = Math.max(5, 5 * Math.ceil(S.fixed.v_ego / 5));
    const x = (sec) => pad.l + sec / S.duration * (W - pad.l - pad.r), y = (v) => H - pad.b - v / vmax * (H - pad.t - pad.b);
    let out = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${t("Ego speed over time")}">`;
    for (const v of [0, vmax / 2, vmax]) out += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y(v)}" y2="${y(v)}" class="grid-line"/><text x="${pad.l - 6}" y="${y(v) + 4}" text-anchor="end" class="axis-text">${fmt(v, 0)} m/s</text>`;
    for (let sec = 0; sec <= S.duration + 1e-9; sec += S.duration > 8 ? 2 : 1) out += `<text x="${x(sec)}" y="${H - 6}" text-anchor="middle" class="axis-text">${sec} s</text>`;
    for (const side of S.rows) {
      const until = Math.min(S.time, side.first_collision_t ?? S.duration), color = ENTITY_COLORS[side.key] || ENTITY_COLORS.nn_waymo;
      const pts = [];
      for (let i = 0; i < S.t.length && S.t[i] <= until + 1e-9; i++) pts.push(`${x(S.t[i]).toFixed(1)},${y(side.v[i]).toFixed(1)}`);
      out += `<polyline points="${pts.join(" ")}" fill="none" stroke="${color}" stroke-width="2.6" stroke-dasharray="${side.key === "reactive" ? "7 5" : side.key === "cv" ? "2 5" : ""}"/>`;
      if (side.first_collision_t != null && S.time >= side.first_collision_t) {
        const cx = x(side.first_collision_t), cy = y(sample(S.t, side.v, side.first_collision_t));
        out += `<path d="M${cx - 6} ${cy - 6}L${cx + 6} ${cy + 6}M${cx + 6} ${cy - 6}L${cx - 6} ${cy + 6}" stroke="#c9302c" stroke-width="3"/>`;
      }
    }
    out += `<line x1="${x(S.time)}" x2="${x(S.time)}" y1="${pad.t}" y2="${H - pad.b}" stroke="#57606a"/></svg>`;
    speedSlot.innerHTML = out;
  }
  function toggle() {
    if (!S.rows || S.loading) return;
    if (S.time >= S.duration) S.time = 0;
    S.playing = !S.playing;
    if (S.playing) requestAnimationFrame(tick);
    update();
  }
  let last = null;
  function tick(stamp) {
    if (!S.playing || !root.isConnected) { last = null; return; }
    if (last != null) {
      const from = S.time, to = Math.min(S.duration, S.time + Math.min(0.1, (stamp - last) / 1000));
      const stop = pauseEvents.checked ? S.events.find((e) => e.t > from + 1e-8 && e.t <= to + 1e-8) : null;
      S.time = stop ? stop.t : to;
      if (stop || S.time >= S.duration) S.playing = false;
      update();
    }
    last = stamp;
    if (S.playing) requestAnimationFrame(tick);
  }
  play.addEventListener("click", toggle);
  slider.addEventListener("input", () => { S.playing = false; S.time = Number(slider.value); update(); });
  showForecast.addEventListener("change", update);
  showScan.addEventListener("change", update);
  const keys = (event) => {
    if (!root.isConnected) { document.removeEventListener("keydown", keys); return; }
    if (event.key === " " && !event.target.closest?.("input,select,textarea,button")) { event.preventDefault(); toggle(); }
  };
  document.addEventListener("keydown", keys);
  new ResizeObserver(() => update()).observe(lanes);
  fetch("/api/config").then((r) => r.json()).then((config) => {
    S.config = config;
    // Hide choices this checkout cannot run (e.g. no 1M Waymo weights).
    for (const b of root.querySelectorAll(".sc-chipset button[data-key]")) {
      const k = b.dataset.key;
      if (k.startsWith("scene|") && !config.scenes[k.slice(6)]) b.hidden = true;
      if (k.startsWith("preset|") && !config.presets[k.slice(7)]) b.hidden = true;
      if (models?.some(([m]) => m === k) && !config.systems[k]) b.hidden = true;
    }
    if (!config.systems[S.model]) S.model = models?.find(([m]) => config.systems[m])?.[0] || "cv";
    load();
  }).catch((error) => { eventLine.textContent = error.message; });
  return root;
}

export function loopSlide() {
  return loopView();
}

/* ================= 11 · Closed-loop test sets ================= */
export function testsetSlide() {
  const root = element("div", { className: "sc-two" }, [element("p", { className: "loading", text: "Loading model card…" })]);
  modelCard().then((card) => {
    const w = card.waymo;
    if (!w) { root.replaceChildren(element("p", { className: "empty panel", text: "The recorded Waymo scaling study (artifacts/waymo_scaling_million) is not in this checkout." })); return; }
    const pick = (cohort, scale) => w.closed_loop.filter((e) => e.cohort === cohort && e.uncertainty_scale === scale).sort((a, b) => a.n_train - b.n_train);
    const rows = (cohort, field) => [0, 1].flatMap((scale) => pick(cohort, scale).map((e) => ({
      x: Math.log10(e.n_train), y: 100 * e[field].mean, group: scale ? "nn_waymo_ua" : "nn_waymo",
      detail: `${scale ? "NN-Waymo-UA" : "NN-Waymo"} · ${nLabel(e.n_train)} · ${fmt(100 * e[field].mean, 1)}%`,
    })));
    const common = { view: "line", percent: true, xLabel: "Training windows (log scale)", xTicks: [3, 4, 5, 6], xFormat: (v) => nLabel(10 ** v) };
    const cv = card.cv_closed_loop, boundary = pick("boundary", 0)[0], primary = pick("primary", 0)[0];
    const top = w.scaling.at(-1), ua = pick("primary", 1).at(-1), b0 = pick("boundary", 0).at(-1);
    root.replaceChildren(
      chart({ ...common, title: t("Boundary suite · collision rate ({n} hard cut-ins)", { n: boundary.scenarios }), yLabel: "Collision rate", yDomain: [0, 30],
        rows: rows("boundary", "collision_rate"),
        refs: [{ y: 100 * cv.boundary_collisions[0] / cv.boundary_collisions[1], label: t("CV {a}/{b}", { a: cv.boundary_collisions[0], b: cv.boundary_collisions[1] }), color: ENTITY_COLORS.cv }] }),
      element("div", { className: "sc-stack-col" }, [
        chart({ ...common, title: t("Primary suite · false braking ({n} benign runs)", { n: primary.benign_scenarios }), yLabel: "False-braking rate", yDomain: [0, 70],
          rows: rows("primary", "false_brake_rate_on_benign"),
          refs: [{ y: 100 * cv.primary_benign_false_brakes[0] / cv.primary_benign_false_brakes[1], label: t("CV {a}/{b}", { a: cv.primary_benign_false_brakes[0], b: cv.primary_benign_false_brakes[1] }), color: ENTITY_COLORS.cv }] }),
        element("p", { className: "callout", text: t("Forecast error fell {gain}% below CV, yet hard cut-ins still end in contact {rate} of the time — the same as CV — and the σ footprint adds {ua} false brakes. Accuracy is necessary, not sufficient.", {
          gain: Math.round((1 - top.val_ade_4s.mean / card.baselines.cv_ade_4s) * 100), rate: pct(b0.collision_rate.mean), ua: pct(ua.false_brake_rate_on_benign.mean),
        }) }),
      ]),
    );
  }).catch((error) => root.replaceChildren(failed(error)));
  return root;
}

/* ================= 12 · Extensions: LiDAR and the car behind ================= */
async function experimentResult(id) {
  const catalog = await fetch("/api/portal").then((r) => r.json());
  const experiment = catalog.find((e) => e.id === id);
  let status = await fetch(`/api/portal/${id}`).then((r) => r.json());
  if (!status.files?.length) status = await fetch(`/api/portal/${id}/snapshot`).then((r) => r.json());
  return renderResults({ ...experiment, title: t(experiment.title) }, status, { focused: true });
}

export function extensionsSlide() {
  const lidar = element("div", { className: "sc-ext" }, [element("p", { className: "loading", text: "Loading recorded results…" })]);
  const rear = element("div", { className: "sc-ext" }, [element("p", { className: "loading", text: "Loading recorded results…" })]);
  experimentResult("exp08").then((node) => lidar.replaceChildren(node)).catch((error) => lidar.replaceChildren(failed(error)));
  experimentResult("exp09").then((node) => rear.replaceChildren(node)).catch((error) => rear.replaceChildren(failed(error)));
  return element("div", { className: "sc-two sc-extensions" }, [
    element("div", {}, [element("h3", { className: "sc-ext-title", text: "Through occlusion: 2D LiDAR replaces perfect tracks" }), lidar]),
    element("div", {}, [element("h3", { className: "sc-ext-title", text: "Behind the ego: does hard braking cause rear-end crashes?" }), rear]),
  ]);
}

/* ================= 13 · LiDAR into the predictor (Plan 3) ================= */
export function lidarNNSlide() {
  const live = loopView({
    rows: ["cv"], model: "ensemble_ua", input: "lidar", inputs: false, lidarLayer: true, scene: "scene|adjacent_partial_occlusion", speed: false,
    models: [["ensemble_ua", "NN-UA · final ensemble"], ["ensemble", "NN · final ensemble"], ["nn_lidar_ua", "NN-UA · LiDAR single"]],
    groups: [["LiDAR scenes", [["scene|occluded_cut_in", "Occluded cut-in"], ["scene|adjacent_partial_occlusion", "Half-hidden neighbour"],
      ["scene|waymo_close", "Waymo close cut-in"], ["preset|tight_fast", "5 m gap · faster merge"]]]],
  });
  const side = element("div", { className: "sc-stack-col" }, [element("p", { className: "loading", text: "Loading recorded results…" })]);
  modelCard().then((card) => {
    const E = card.ensemble, L = card.lidar;
    if (!E?.stress.length) { side.replaceChildren(element("p", { className: "empty panel", text: "artifacts/plan3_merged_validation is not in this checkout." })); return; }
    const get = (family, variant) => E.stress.find((r) => r.family === family && r.variant === variant);
    const variants = [["cv", "cv"], ["nn_lidar_ua", "nn_lidar_ua05"], ["ensemble", "merged_k00"], ["ensemble_ua", "merged_k10"]];
    const metrics = [
      ["Half-hidden car", "stress_partial_occlusion", (m) => 1 - m.phantom_or_brake_rate],
      ["Occluded cut-in", "stress_occluded_cut_in", (m) => m.safe_both_rate],
      ["Noisy lead brake", "stress_noisy_lead_brake", (m) => 1 - m.front_collision_rate],
    ];
    const po = (v) => get("stress_partial_occlusion", v), lb = (v) => get("stress_noisy_lead_brake", v), oc = (v) => get("stress_occluded_cut_in", v);
    side.replaceChildren(
      kpis([
        [`${fmt(E.open_loop.lidar.ade_2s, 2)} m`, t("2 s ADE on {n} LiDAR validation windows (LiDAR single {s} m)", { n: E.open_loop.lidar.n.toLocaleString(), s: fmt(L?.open_loop_ablation.at(-1).val_ade_2s, 2) }), ENTITY_COLORS.ensemble],
        [pct(po("merged_k10").phantom_or_brake_rate), t("phantom brakes beside a half-hidden car (CV {cv})", { cv: pct(po("cv").phantom_or_brake_rate) }), ENTITY_COLORS.ensemble],
        [pct(lb("merged_k10").front_collision_rate), t("front hits on noisy lead brake (CV {cv})", { cv: pct(lb("cv").front_collision_rate) }), ENTITY_COLORS.ensemble],
      ]),
      chart({
        title: "Stress tests on LiDAR tracks · 20 runs each", note: "Higher is better. Half-hidden: no phantom brake. Occluded cut-in: no front or rear collision. Noisy lead brake: no front collision.",
        view: "bar", percent: true, yDomain: [0, 100], xLabel: "Stress test", yLabel: "Share of runs",
        rows: metrics.flatMap(([name, family, f]) => variants.filter(([, v]) => get(family, v)).map(([g, v]) => ({ x: name, y: Math.round(100 * f(get(family, v))), group: g }))),
      }),
      conclude(t("With LiDAR tracks the final ensemble never hits the car ahead and brakes for nothing less often than CV ({a} vs {b}). Its weak spot: after occluded cut-ins the car behind still hits it in {c} of runs (LiDAR single NN-UA: {d}).", {
        a: pct(po("merged_k10").phantom_or_brake_rate), b: pct(po("cv").phantom_or_brake_rate),
        c: pct(oc("merged_k10").rear_collision_rate), d: pct(oc("nn_lidar_ua05").rear_collision_rate),
      })),
    );
  }).catch((error) => side.replaceChildren(failed(error)));
  return element("div", { className: "sc-lidar" }, [live, side]);
}

/* ================= 14 · Closing traffic animation ================= */
// A looping four-lane highway: traffic flows past, and every few seconds a car cuts in front of
// the ego. Its CV forecast (blue, dotted) runs straight on; the ensemble forecast (violet, with σ)
// bends into the ego lane and the ego brakes early. Purely illustrative, no simulator data.
function trafficCanvas() {
  const canvas = element("canvas", { className: "sc-traffic", "aria-label": t("Animated highway: a car cuts in and the ego brakes on the network's forecast") });
  const LANE = 3.5, Y = [-5.25, -1.75, 1.75, 5.25], EGO_LANE = 1, CYCLE = 9, CRUISE = 24;
  const COLORS = ["#8a96a2", "#a8b3bd", "#6f7d89", "#9aa6b0", "#7f8c97", "#b5bec6"];
  const rand = (lo, hi) => lo + Math.random() * (hi - lo);
  const ego = { x: 0, v: CRUISE };
  let cars = [], cutter = null, clock = CYCLE - 0.6, last = null, cycle = -1;
  const spawn = (x) => {
    const lane = [0, 2, 3][Math.floor(Math.random() * 3)];
    if (cars.some((c) => c.lane === lane && Math.abs(c.x - x) < 14)) return;
    if (cutter && lanesOf(cutter).includes(lane) && Math.abs(cutter.x - x) < 14) return;
    const v0 = rand(21, 29);
    cars.push({ lane, x, y: Y[lane], v: v0, v0, color: COLORS[Math.floor(Math.random() * COLORS.length)] });
  };
  for (let x = -40; x < 90; x += 9) spawn(x + rand(-3, 3));
  const LEN = 4.8;
  const lanesOf = (o) => Y.map((y, i) => (Math.abs(o.y - y) < 2.4 ? i : -1)).filter((i) => i >= 0);
  // Intelligent-driver-model following: every car keeps a gap to whatever is ahead in its lane
  // (including the cut-in car while it straddles two lanes), so nobody drives through anybody.
  function follow(dt) {
    const movers = [...cars, ...(cutter ? [cutter] : [])];
    for (const o of movers) {
      let lead = null;
      for (const q of [...movers, { x: ego.x, v: ego.v, y: Y[EGO_LANE] }]) {
        if (q === o || q.x <= o.x || !lanesOf(q).some((l) => lanesOf(o).includes(l))) continue;
        if (!lead || q.x < lead.x) lead = q;
      }
      const v0 = o.v0 ?? o.v, aMax = 2.0, b = 3.0;
      let a = aMax * (1 - (o.v / v0) ** 4);
      if (lead) {
        const gap = Math.max(0.1, lead.x - o.x - LEN), dv = o.v - lead.v;
        const want = 2 + o.v * 1.1 + (o.v * dv) / (2 * Math.sqrt(aMax * b));
        a = aMax * (1 - (o.v / v0) ** 4 - (Math.max(0, want) / gap) ** 2);
      }
      o.v = Math.max(0, o.v + Math.max(-8, a) * dt);
      o.x += o.v * dt;
      if (lead) o.x = Math.min(o.x, lead.x - LEN - 0.6); // hard guard: never overlap
    }
  }
  const smooth = (m) => { m = Math.min(1, Math.max(0, m)); return m * m * (3 - 2 * m); };
  function step(dt) {
    clock += dt;
    if (Math.floor(clock / CYCLE) !== cycle) { // a new cut-in starts in the lane to the left of the ego
      cycle = Math.floor(clock / CYCLE);
      cars = cars.filter((c) => !(c.lane === 2 && Math.abs(c.x - ego.x - 16) < 14));
      cutter = { lane: 2, x: ego.x + 15, y: Y[2], v: CRUISE - 3, v0: CRUISE - 3, color: "#c7ccd1", start: clock };
    }
    // Ego: cruise, brake hard once the forecast says the car will be in our lane, then recover.
    const tc = cutter ? clock - cutter.start : 99;
    const a = tc > 1.3 && tc < 2.9 ? -4.5 : ego.v < CRUISE ? 1.8 : 0;
    ego.v = Math.min(CRUISE, ego.v + a * dt); ego.x += ego.v * dt; ego.braking = a < 0 ? "hard" : "off";
    if (cutter && lanesOf(cutter).includes(EGO_LANE) && cutter.x > ego.x) {
      const room = cutter.x - LEN - 0.6;
      if (ego.x > room) { ego.x = room; ego.v = Math.min(ego.v, cutter.v); }
    }
    follow(dt);
    cars = cars.filter((c) => c.x - ego.x > -45 && c.x - ego.x < 100);
    if (Math.random() < dt * 1.6) spawn(Math.random() < .5 ? ego.x + rand(85, 95) : ego.x - rand(38, 42));
    if (cutter) {
      const m = smooth((tc - 0.8) / 2.6);
      cutter.y = Y[2] + (Y[EGO_LANE] - Y[2]) * m;
      cutter.heading = Math.atan2((Y[EGO_LANE] - Y[2]) * (smooth((tc - 0.75) / 2.6) - smooth((tc - 0.85) / 2.6)), cutter.v * 0.1);
      if (tc > 3.4) cutter.v0 = Math.max(cutter.v0, ego.v + 3);
      if (cutter.x - ego.x > 110) cutter = null;
    }
  }
  function draw() {
    const [c, w, h] = context(canvas); if (!w || !h) return;
    const s = Math.min(w / 72, h / 16);
    const v = view(w, h, ego.x + (w * 0.22) / s, 0, s);
    road(c, v, { lines: [-7, -3.5, 0, 3.5, 7].map((y) => [[v.cx - 400, y], [v.cx + 400, y]]), lane: LANE, mapped: false });
    for (const o of cars) car(c, v, o.x, o.y, 0, { color: o.color, brake: o.lane === EGO_LANE ? "off" : "off" });
    if (cutter) {
      const tc = clock - cutter.start;
      if (tc > 0.9 && tc < 3.6) {
        const lat = (cutter.y - Y[2]) / (Y[EGO_LANE] - Y[2]);
        const vy = (Y[EGO_LANE] - Y[2]) * (smooth((tc - 0.75) / 2.6) - smooth((tc - 0.85) / 2.6)) / 0.1;
        const cv = Array.from({ length: 20 }, (_, k) => [cutter.x + cutter.v * (k + 1) * 0.1, cutter.y + vy * (k + 1) * 0.1]);
        forecast(c, v, [cutter.x, cutter.y], cv, ROAD_COLORS.cv, { dash: [2, 6], width: 2.6, alpha: .9 });
        const nn = Array.from({ length: 20 }, (_, k) => {
          const m = smooth((tc + (k + 1) * 0.1 - 0.8) / 2.6);
          return [cutter.x + cutter.v * (k + 1) * 0.1, Y[2] + (Y[EGO_LANE] - Y[2]) * Math.max(m, lat)];
        });
        for (const k of [4, 9, 14, 19]) sigma(c, v, nn[k], [0.35 + k * 0.05, 0.18 + k * 0.03], 0, ROAD_COLORS.ensemble);
        forecast(c, v, [cutter.x, cutter.y], nn, ROAD_COLORS.ensemble, { width: 3.4, dot: 4 });
        const [px, py] = v.p(...nn[19]);
        c.font = "650 15px Inter, system-ui, sans-serif";
        const tag = (text, x, y, color, dy) => {
          const fits = x + 12 + c.measureText(text).width < w - 8;
          c.textAlign = fits ? "left" : "right"; c.fillStyle = color;
          c.fillText(text, fits ? x + 12 : x - 10, fits ? y + 5 : y + dy);
        };
        tag(t("NN ensemble"), px, py, ROAD_COLORS.ensemble, -14);
        const [qx, qy] = v.p(...cv[19]);
        tag("CV", qx, qy, ROAD_COLORS.cv, 20);
      }
      car(c, v, cutter.x, cutter.y, cutter.heading || 0, { color: cutter.color, label: t("Cut-in") });
    }
    car(c, v, ego.x, Y[EGO_LANE], 0, { color: "#2f6f9c", label: t("Ego"), brake: ego.braking, halo: ego.braking === "hard" ? "rgba(255,60,60,.55)" : null });
    // Speed readout, bottom right.
    const text = `${t("Ego")} ${fmt(ego.v * 3.6, 0)} km/h${ego.braking === "hard" ? " · " + t("braking") : ""}`;
    c.font = "650 15px Inter, system-ui, sans-serif"; c.textAlign = "right";
    const tw = c.measureText(text).width;
    c.fillStyle = "rgba(11,16,19,.75)"; c.beginPath(); c.roundRect(w - tw - 30, h - 38, tw + 20, 28, 8); c.fill();
    c.fillStyle = ego.braking === "hard" ? "#ff8a80" : "rgba(220,228,235,.9)"; c.fillText(text, w - 20, h - 19);
  }
  const frame = (stamp) => {
    if (!canvas.isConnected) { if (last !== null) return; requestAnimationFrame(frame); return; }
    if (last != null) step(Math.min(0.05, (stamp - last) / 1000));
    last = stamp;
    draw();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  canvas.trafficState = () => ({ ego: { ...ego, y: Y[EGO_LANE] }, cars: cars.map((o) => ({ ...o })), cutter: cutter && { ...cutter } });
  return canvas;
}

/* ================= 14 · Conclusions ================= */
export function conclusionSlide() {
  const cards = element("div", { className: "sc-final" });
  const limits = element("p", { className: "sc-final-limits" });
  const root = element("div", { className: "sc-conclusion-v2" }, [trafficCanvas(), cards, limits]);
  Promise.all([modelCard(), showcaseData().catch(() => null)]).then(([card, data]) => {
    const w = card.waymo, top = w?.scaling.at(-1);
    const gain = w ? Math.round((1 - top.val_ade_4s.mean / card.baselines.cv_ade_4s) * 100) : null;
    const lead = data?.exp05, saved = data?.exp06.counts.predict_safety;
    const b0 = w?.closed_loop.filter((e) => e.cohort === "boundary" && e.uncertainty_scale === 0).sort((a, b) => a.n_train - b.n_train).at(-1);
    const item = (value, color, head, text) => element("article", { style: `--series:${color}` }, [
      element("strong", { className: "sc-final-value", text: value }), element("h3", { text: head }), element("p", { text }),
    ]);
    cards.replaceChildren(
      item(lead ? `≈ ${fmt(lead.median_when_earlier.cv, 1)} s` : "—", ENTITY_COLORS.cv, "Prediction buys time",
        t("CV brakes about 1 s earlier when it helps and avoids {n} of 252 cut-ins that Reactive cannot.", { n: saved ?? "—" })),
      item(gain != null ? `−${gain}%` : "—", ENTITY_COLORS.ensemble, "Real data, better forecasts",
        "4 s error vs CV with 1M Waymo windows; the final ensemble stays accurate on LiDAR tracks too."),
      item(b0 ? pct(b0.collision_rate.mean) : "—", "#c9302c", "Better forecasts ≠ fewer crashes",
        "Hard cut-ins still collide as often as with CV: the car must brake before the cutter moves."),
    );
    limits.replaceChildren(element("b", { text: "Limits" }), " ",
      element("span", { text: "Simulated scenarios and a few replayed Waymo clips, not real-world crash rates." }));
  }).catch((error) => cards.replaceChildren(failed(error)));
  return root;
}
