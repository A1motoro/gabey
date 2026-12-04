/* Showcase slides built from recorded results (showcase_data.json, the Waymo scaling study)
   and from live simulator calls. Python owns every number; this module only draws. */
import { t } from "./portal-i18n.js";
import { ENTITY_COLORS, chart, element, fmt, label } from "./portal-charts.js";
import { laneReplayCard } from "./portal-lane-card.js";
import { modelCard } from "./portal-model.js";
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
  const every = (n) => n > 9 ? 2 : 1;
  ys.forEach((y, j) => j % every(ys.length) || root.append(svg("text", { x: left - 5, y: top + (ys.length - 1 - j) * ch + ch / 2 + 3, "text-anchor": "end", class: "heat-axis" }, fmt(y, 0))));
  xs.forEach((x, i) => i % every(xs.length) || root.append(svg("text", { x: left + i * cw + cw / 2, y: top + ys.length * ch + 11, "text-anchor": "middle", class: "heat-axis" }, fmt(x, 0))));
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
        return element("figure", {}, [element("figcaption", { className: "sc-mult-title", text: t("cut-in at {cut} s · lane change {lc} s", { cut, lc }) }), heatGrid({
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
        replaySlot.replaceChildren(card);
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
          "Same road, same starting state; each cell compares how the two systems ended.", grids),
      ]),
      element("div", { className: "sc-landscape-right" }, [
        panel("Outcome share", null, stack, legendRow(order.filter((k) => counts[k]).map((k) => [CATEGORY[k][0], CATEGORY[k][1], counts[k]]))),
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
    let threshold = thresholds.includes(2) ? 2 : thresholds[0];
    const maps = element("div", { className: "sc-maps" });
    const picker = element("div", { className: "sc-chips", role: "group", "aria-label": t("TTC threshold") });
    function draw() {
      for (const button of picker.children) button.setAttribute("aria-pressed", String(Number(button.dataset.value) === threshold));
      maps.replaceChildren(...exp03.systems.map((system) => {
        const cells = new Map(exp03.cells[`${system}|${threshold}`].map(([g, r, o]) => [`${g}|${r}`, o]));
        const hazardous = [...cells.values()].filter((o) => o !== "benign");
        const collided = hazardous.filter((o) => o === "collision" || o === "late").length;
        return element("figure", { style: `--series:${ENTITY_COLORS[system] || "#57606a"}` }, [
          element("figcaption", {}, [element("strong", { text: label(system) }), element("span", { text: t("{rate} collide", { rate: pct(collided / Math.max(1, hazardous.length)) }) })]),
          heatGrid({ xs: exp03.axes.gap_d, ys: exp03.axes.rel_v, compact: true,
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
        }), legendRow([...new Set(exp02.tradeoff.map((r) => r.system))].map((sys) => [ENTITY_COLORS[sys] || "#57606a", label(sys)])), tradeoffPlot(exp02.tradeoff)),
      panel("Where each system still collides", "Initial gap (x, m) against relative speed (y, m/s) on the cut-in grid. Pick a TTC threshold:",
        picker, maps, legendRow(Object.values(OUTCOME).map(([c, n]) => [c, n]))),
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
        lead, axis),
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
    const subsets = element("div", { className: "sc-subsets" }, w.scaling.map((s) => element("div", {}, [
      element("strong", { text: nLabel(s.n_train) }),
      element("div", { className: "bar-track" }, [Object.assign(element("i"), { style: `width:${Math.log10(s.n_train) / 6 * 100}%;background:${ENTITY_COLORS.nn_waymo}` })]),
      element("span", { text: t("{scenes} scenes", { scenes: s.scene_count.toLocaleString() }) }),
    ])));
    root.replaceChildren(
      panel("From raw logs to a training set", null, flow),
      element("div", { className: "sc-stack-col" }, [
        kpis([
          [w.training_pool_windows.toLocaleString(), "training windows", ENTITY_COLORS.nn_waymo],
          [w.scaling.at(-1).scene_count.toLocaleString(), "training scenes", ENTITY_COLORS.nn_waymo],
          [`${w.processed_gb} GB`, "of WOMD processed"],
          [w.validation_windows.toLocaleString(), "frozen validation windows"],
        ]),
        panel("What one sample looks like", null, window),
        panel(t("Four nested training sets · {pool} windows in the pool", { pool: w.training_pool_windows.toLocaleString() }),
          "Each size is trained with three seeds; bar length is log-scaled. Smaller sets are nested inside the larger ones.", subsets),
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
      chart({ ...common, title: t("4 s ADE: {value} m at 1M windows, {gain}% below CV", { value: fmt(top.val_ade_4s.mean, 2), gain: Math.round((1 - top.val_ade_4s.mean / cv) * 100) }),
        note: t("Mean of {seeds} seeds on {windows} frozen validation windows; seed SD ≤ {sd} m.", { seeds: top.seeds, windows: w.validation_windows.toLocaleString(), sd: fmt(Math.max(...w.scaling.map((s) => s.val_ade_4s.std)), 2) }),
        yLabel: "ADE over 4 s (m)", yDomain: [0, 2.75], rows: rows("val_ade_4s", (v) => `${fmt(v, 3)} m`),
        refs: [{ y: cv, label: t("Constant velocity {value} m", { value: fmt(cv, 2) }), color: ENTITY_COLORS.cv },
          { y: synth, label: t("NN trained on synthetic data {value} m", { value: fmt(synth, 2) }), color: ENTITY_COLORS.nn }] }),
      element("div", { className: "sc-stack-col" }, [
        chart({ ...common, title: "Final-point error after 4 s", yLabel: "FDE (m)", yDomain: [0, 5], rows: rows("val_fde_4s", (v) => `${fmt(v, 2)} m`) }),
        chart({ ...common, title: "Uncertainty quality (NLL, lower is better)", yLabel: "NLL", yDomain: [0, 3], rows: rows("val_nll", (v) => fmt(v, 2)) }),
      ]),
    );
  }).catch((error) => root.replaceChildren(failed(error)));
  return root;
}

/* ================= 09 · Uncertainty σ ================= */
const MAX_SIDE_PAD = 1.5; // m per side, as in pbs.risk.assessors

export function sigmaSlide() {
  const S = { data: null, step: 0, scale: 1 };
  const canvas = element("canvas", { className: "sc-sigma-canvas", "aria-label": "Forecast with σ ellipses and the inflated collision footprints" });
  const stepInput = element("input", { type: "range", min: "0", max: "1", value: "0", "aria-label": "Forecast time" });
  const scaleInput = element("input", { type: "range", min: "0", max: "2", step: "0.1", value: "1", "aria-label": "Uncertainty scale" });
  const readout = element("div", { className: "sc-sigma-readout" });
  const calib = element("div", { className: "sc-calib" });
  const root = element("div", { className: "sc-sigma" }, [
    element("div", { className: "sc-sigma-stage" }, [canvas, element("div", { className: "sc-sigma-controls" }, [
      element("label", {}, [element("span", { text: "Forecast time" }), stepInput]),
      element("label", {}, [element("span", { text: "UA scale k" }), scaleInput, element("output", { className: "sc-k" })]),
    ])]),
    element("aside", { className: "sc-stack-col" }, [
      panel("How NN-UA uses σ", null, element("ol", { className: "sc-steps" }, [
        element("li", { text: "The network predicts a mean path and σ_lon, σ_lat for every 0.1 s." }),
        element("li", { text: "NN-UA grows the other car's footprint by 2·min(k·σ, 1.5 m) in each direction." }),
        element("li", { text: "The swept TTC uses the bigger footprint, so braking starts earlier when the model is unsure." }),
      ]), readout),
      calib,
    ]),
  ]);
  function draw() {
    const d = S.data; if (!d) return;
    const step = d.agents[0].steps[S.step], e = step.models.nn_waymo || step.models.nn;
    const [c, w, h] = context(canvas); if (!w || !h) return;
    const origin = step.history.at(-1), end = e.mean.at(-1);
    const heading = Math.atan2(e.mean[2][1] - origin[1], e.mean[2][0] - origin[0]);
    const s = Math.min(w / (Math.abs(end[0] - origin[0]) + 18), h / 12);
    const v = view(w, h, (origin[0] + end[0]) / 2, (origin[1] + end[1]) / 2, s);
    road(c, v, { lines: d.lane_lines.map((y) => [[v.cx - 300, y], [v.cx + 300, y]]), lane: d.lane_width, mapped: false });
    if (step.truth.length) forecast(c, v, origin, step.truth, "#e9eef2", { dash: [7, 6], width: 2, alpha: .8, dot: 3 });
    for (const k of [9, 19, 29]) {
      const std = e.std[k], at = e.mean[k];
      sigma(c, v, at, std, heading, "#2fd3a8");
      footprint(c, v, at, heading, 4.8, 2.0, "rgba(233,238,242,.55)");
      const pl = 2 * Math.min(S.scale * std[0], MAX_SIDE_PAD), pw = 2 * Math.min(S.scale * std[1], MAX_SIDE_PAD);
      footprint(c, v, at, heading, 4.8 + pl, 2.0 + pw, "#2fd3a8");
      const [px, py] = v.p(...at);
      c.font = "600 12px Inter, system-ui, sans-serif"; c.fillStyle = "#c9f5e7"; c.textAlign = "center";
      c.fillText(`${(k + 1) / 10} s · +${fmt(pl, 1)} × +${fmt(pw, 1)} m`, px, py - (2 + pw) * s / 2 - 8);
    }
    forecast(c, v, origin, e.mean, "#2fd3a8", { width: 3.4 });
    car(c, v, ...origin, heading, { color: "#a5b1bc", label: t("Target") });
    scaleBar(c, v);
    const std3 = e.std[29];
    readout.replaceChildren(element("p", { text: t("At 3 s: σ_lon {lon} m, σ_lat {lat} m → footprint {L} × {W} m instead of 4.8 × 2.0 m (k = {k}).", {
      lon: fmt(std3[0], 2), lat: fmt(std3[1], 2), k: fmt(S.scale, 1),
      L: fmt(4.8 + 2 * Math.min(S.scale * std3[0], MAX_SIDE_PAD), 1), W: fmt(2 + 2 * Math.min(S.scale * std3[1], MAX_SIDE_PAD), 1),
    }) }));
    root.querySelector(".sc-k").textContent = fmt(S.scale, 1);
  }
  stepInput.addEventListener("input", () => { S.step = Number(stepInput.value); draw(); });
  scaleInput.addEventListener("input", () => { S.scale = Number(scaleInput.value); draw(); });
  new ResizeObserver(draw).observe(canvas);
  modelCard().then(async (card) => {
    const scene = Object.keys(card.scenes).find((k) => /hazardous/.test(card.scenes[k])) || Object.keys(card.scenes)[0];
    S.data = await post("/api/forecast", { scene_id: scene });
    const steps = S.data.agents[0].steps;
    stepInput.max = String(steps.length - 1);
    // Start where the cut-in is under way: the step with the largest lateral σ at 3 s.
    S.step = steps.reduce((best, st, i) => (st.models.nn_waymo?.std?.[29]?.[1] ?? 0) > (steps[best].models.nn_waymo?.std?.[29]?.[1] ?? 0) && st.truth.length >= 30 ? i : best, 0);
    stepInput.value = String(S.step);
    draw();
    const w = card.waymo;
    if (w) {
      const ua = w.closed_loop.filter((e) => e.cohort === "primary" && e.uncertainty_scale === 1).sort((a, b) => a.n_train - b.n_train).at(-1);
      const plain = w.closed_loop.filter((e) => e.cohort === "primary" && e.uncertainty_scale === 0).sort((a, b) => a.n_train - b.n_train).at(-1);
      calib.replaceChildren(chart({
        title: "…but σ is too wide", note: "Share of lateral errors inside ±1σ. A calibrated Gaussian puts 68.3% there; ours puts about 89%.",
        view: "bar", percent: true, xLabel: "Training windows", yLabel: "Coverage", yDomain: [0, 100],
        rows: w.scaling.map((s) => ({ x: nLabel(s.n_train), y: 100 * s.cov_1sigma_lat.mean, group: "nn_waymo" })), refs: [{ y: 68.27, label: "", color: "#57606a" }],
      }), element("p", { className: "callout", text: t("Too-wide σ means too-big footprints: at 1M windows NN-UA false-brakes on {ua} of benign runs, against {plain} without σ.", {
        ua: pct(ua.false_brake_rate_on_benign.mean), plain: pct(plain.false_brake_rate_on_benign.mean),
      }) }));
    }
  }).catch((error) => readout.replaceChildren(failed(error)));
  return root;
}

/* ================= 10 · Live closed loop, three lanes ================= */
const LOOP_MODELS = ["nn_waymo_ua", "nn_waymo", "nn_ua", "nn"];
const isBrake = (a) => ["brake", "soft_brake", "hard_brake"].includes(a);
const sample = (ts, vs, x) => {
  let lo = 0, hi = ts.length - 1;
  if (x <= ts[0]) return vs[0];
  if (x >= ts[hi]) return vs[hi];
  while (lo + 1 < hi) { const m = (lo + hi) >> 1; if (ts[m] <= x) lo = m; else hi = m; }
  return vs[lo] + (vs[hi] - vs[lo]) * (x - ts[lo]) / (ts[hi] - ts[lo] || 1);
};
const at = (track, x) => [sample(track.t, track.x, x), sample(track.t, track.y, x)];

export function loopSlide() {
  const S = { rows: null, time: 0, playing: false, loading: false, events: [] };
  const sceneSelect = element("select", { "aria-label": "Scene" });
  const modelSelect = element("select", { "aria-label": "Model row" });
  const policySelect = element("select", { "aria-label": "Braking policy" }, [["staged", "L3 · staged"], ["hysteresis", "L2 · hysteresis"]].map(([value, text]) => element("option", { value, text })));
  const showForecast = element("input", { type: "checkbox", checked: "" });
  const lanes = element("div", { className: "sc-lanes" });
  const speedSlot = element("div", { className: "sc-speed" });
  const eventLine = element("p", { className: "sc-event", role: "status" });
  const play = element("button", { type: "button", className: "primary play", text: "Play" });
  const slider = element("input", { type: "range", min: "0", max: "10", step: "0.01", value: "0", "aria-label": "Simulation time" });
  const clock = element("output", { className: "timecode" });
  const pauseEvents = element("input", { type: "checkbox", checked: "" });
  const root = element("div", { className: "sc-loop" }, [
    element("div", { className: "forecast-toolbar" }, [
      element("label", { className: "select-field" }, [element("span", { text: "Scene" }), sceneSelect]),
      element("label", { className: "select-field" }, [element("span", { text: "Model row" }), modelSelect]),
      element("label", { className: "select-field" }, [element("span", { text: "Braking" }), policySelect]),
      element("label", { className: "check-field" }, [showForecast, element("span", { text: "Show forecasts" })]),
    ]),
    lanes,
    element("div", { className: "sc-loop-bottom" }, [speedSlot, element("div", {}, [eventLine,
      element("label", { className: "check-field" }, [pauseEvents, element("span", { text: "Pause at first brakes and contact" })])])]),
    element("div", { className: "forecast-transport playback-controls" }, [play, slider, clock]),
  ]);

  async function load() {
    S.loading = true; S.playing = false;
    eventLine.textContent = t("Simulating three closed loops…");
    const [kind, key] = sceneSelect.value.split("|");
    const base = { left_system: "reactive", left_input: "trajectory", right_input: "trajectory", policy: policySelect.value, vehicle_width: 2, noise_level: "none" };
    const scene = kind === "preset" ? { scene_id: "synthetic", ...S.config.presets[key].params } : { scene_id: key };
    try {
      const [a, b] = await Promise.all([post("/api/simulate", { ...base, ...scene, right_system: "cv" }),
        post("/api/simulate", { ...base, ...scene, right_system: modelSelect.value })]);
      S.rows = [["reactive", a.panels.left], ["cv", a.panels.right], [modelSelect.value, b.panels.right]].map(([sys, side]) => ({ ...side, key: sys }));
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
      buildLanes();
    } catch (error) {
      eventLine.textContent = error.message;
    }
    S.loading = false; update();
  }
  function camera() {
    let xmin = -8, xmax = 18, ymin = -2, ymax = 2;
    for (const side of S.rows) {
      const until = side.first_collision_t ?? S.duration;
      for (let k = 0; k < S.t.length && S.t[k] <= until; k += 2) for (const a of S.agents) {
        const [x, y] = at(a, S.t[k]), dx = x - side.x[k], dy = y - side.y[k];
        if (Math.hypot(dx, dy) > 45) continue;
        xmin = Math.min(xmin, dx - 3); xmax = Math.max(xmax, dx + 3); ymin = Math.min(ymin, dy - 2); ymax = Math.max(ymax, dy + 2);
      }
    }
    return { dx: (xmin + xmax) / 2, dy: (ymin + ymax) / 2, width: xmax - xmin, height: ymax - ymin };
  }
  function buildLanes() {
    lanes.replaceChildren(...S.rows.map((side) => {
      const color = ENTITY_COLORS[side.key] || ENTITY_COLORS.nn_waymo;
      side.dom = {
        state: element("span", { className: "state" }), v: element("strong"), ttc: element("strong"), brake: element("strong"),
        canvas: element("canvas", { "aria-label": t("{system} closed-loop road view", { system: side.label }) }),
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
    speedChart();
  }
  function drawLane(side) {
    const contact = side.first_collision_t, hit = contact != null && S.time >= contact;
    const time = hit ? contact : Math.min(S.time, S.duration);
    const pos = Math.min(time / S.dt, S.t.length - 1), j = Math.floor(pos + 1e-8), f = pos - j, n = Math.min(j + 1, S.t.length - 1);
    const ex = side.x[j] + (side.x[n] - side.x[j]) * f, ey = side.y[j] + (side.y[n] - side.y[j]) * f;
    const action = side.action[Math.min(j, side.action.length - 1)], done = j >= side.executed_steps;
    side.dom.state.className = "state " + (hit ? "contact" : done ? "clear" : action);
    side.dom.state.textContent = hit ? `✕ ${t("Contact")} ${contact.toFixed(2)} s` : done ? (side.summary.collision ? t("Contact") : `✓ ${t("No contact")}`) : t(action.replaceAll("_", " "));
    side.dom.v.textContent = `${fmt(sample(S.t, side.v, time), 1)} m/s`;
    side.dom.ttc.textContent = side.ttc[j] == null ? "—" : `${fmt(side.ttc[j], 1)} s`;
    const onset = side.summary.brake_onset_t;
    side.dom.brake.textContent = onset != null && onset <= time + 1e-8 ? `${fmt(onset, 2)} s` : "—";
    side.dom.row.classList.toggle("contact", hit);
    const [c, w, h] = context(side.dom.canvas); if (!w || !h) return;
    const cam = S.camera, s = Math.min(w / Math.max(cam.width + 10, 34), (h - 8) / Math.max(cam.height + 3, 9));
    const v = view(w, h, ex + cam.dx, ey + cam.dy, s);
    const mapped = S.source.road_kind === "recorded road markings";
    const lines = S.road?.length ? S.road : [-S.lane / 2, S.lane / 2, S.lane * 1.5].map((y) => [[v.cx - 300, y], [v.cx + 300, y]]);
    road(c, v, { lines, lane: S.lane, mapped });
    const color = ENTITY_COLORS[side.key] || ENTITY_COLORS.nn_waymo, light = shade(color, .25);
    if (showForecast.checked) for (const frame of side.frames[j] || []) {
      if (!frame.predicted.length) continue;
      const start = [frame.observed.x.at(-1), frame.observed.y.at(-1)];
      if (frame.predicted_std) for (const k of [9, 19, 29]) if (frame.predicted[k]) sigma(c, v, frame.predicted[k], frame.predicted_std[k], frame.observed.heading_last, light);
      for (const box of frame.forecast_boxes || []) footprint(c, v, frame.predicted[box.step - 1], box.heading, box.length, box.width, light);
      forecast(c, v, start, frame.predicted, light, { width: 3, dash: side.key === "cv" ? [2, 6] : [] });
    }
    const L = S.fixed.vehicle_length_m, W = S.fixed.vehicle_width_m;
    for (const a of S.agents) car(c, v, ...at(a, time), sample(a.t, a.heading, time), { color: "#8a96a2", length: L, width: W, label: S.agents.length === 1 ? t("Cut-in") : null });
    const braking = !hit && !done && isBrake(action);
    car(c, v, ex, ey, side.heading[j], { color: shade(color, -.1), length: L, width: W, label: t("Ego"), brake: braking ? (action === "soft_brake" ? "soft" : "hard") : "off" });
    if (hit) {
      const near = S.agents.map((a) => at(a, contact)).sort((p, q) => Math.hypot(p[0] - ex, p[1] - ey) - Math.hypot(q[0] - ex, q[1] - ey))[0];
      if (near) burst(c, v, (ex + near[0]) / 2, (ey + near[1]) / 2);
    }
    scaleBar(c, v);
  }
  function speedChart() {
    const W = Math.max(300, speedSlot.clientWidth), H = Math.max(110, speedSlot.clientHeight);
    const pad = { l: 40, r: 12, t: 10, b: 24 }, vmax = Math.max(5, 5 * Math.ceil(S.fixed.v_ego / 5));
    const x = (s) => pad.l + s / S.duration * (W - pad.l - pad.r), y = (v) => H - pad.b - v / vmax * (H - pad.t - pad.b);
    let out = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${t("Ego speed over time")}">`;
    for (const v of [0, vmax / 2, vmax]) out += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y(v)}" y2="${y(v)}" class="grid-line"/><text x="${pad.l - 6}" y="${y(v) + 4}" text-anchor="end" class="axis-text">${fmt(v, 0)} m/s</text>`;
    for (let s = 0; s <= S.duration + 1e-9; s += S.duration > 8 ? 2 : 1) out += `<text x="${x(s)}" y="${H - 6}" text-anchor="middle" class="axis-text">${s} s</text>`;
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
  for (const select of [sceneSelect, modelSelect, policySelect]) select.addEventListener("change", load);
  const keys = (event) => {
    if (!root.isConnected) { document.removeEventListener("keydown", keys); return; }
    if (event.key === " " && !event.target.closest?.("input,select,textarea,button")) { event.preventDefault(); toggle(); }
  };
  document.addEventListener("keydown", keys);
  new ResizeObserver(() => update()).observe(lanes);
  fetch("/api/config").then((r) => r.json()).then((config) => {
    S.config = config;
    for (const [key, preset] of Object.entries(config.presets)) sceneSelect.append(element("option", { value: `preset|${key}`, text: `${t("Synthetic")} · ${t(preset.label)}` }));
    for (const [key, name] of Object.entries(config.scenes)) if (key.startsWith("waymo")) sceneSelect.append(element("option", { value: `scene|${key}`, text: t(name) }));
    sceneSelect.value = config.presets.tight_fast ? "preset|tight_fast" : sceneSelect.options[0].value;
    for (const key of LOOP_MODELS) if (config.systems[key]) modelSelect.append(element("option", { value: key, text: t(config.systems[key]) }));
    load();
  }).catch((error) => { eventLine.textContent = error.message; });
  return root;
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

/* ================= 13 · Conclusions ================= */
export function conclusionSlide() {
  const items = element("ol", { className: "sc-takeaways" });
  const limits = element("div", { className: "panel sc-limits" });
  const strip = element("div", { className: "sc-conclusion-kpis" });
  const next = element("div", { className: "panel sc-next" });
  const root = element("div", { className: "sc-conclusion" }, [element("div", { className: "sc-stack-col" }, [items, strip]), element("div", { className: "sc-stack-col" }, [limits, next])]);
  Promise.all([modelCard(), showcaseData().catch(() => null)]).then(([card, data]) => {
    const w = card.waymo, fx = card.fixtures;
    const top = w?.scaling.at(-1);
    const gain = w ? Math.round((1 - top.val_ade_4s.mean / card.baselines.cv_ade_4s) * 100) : null;
    const lead = data?.exp05;
    const cvTrade = data?.exp02.tradeoff.filter((r) => r.system === "cv");
    items.replaceChildren(
      element("li", {}, [element("strong", { text: "Prediction buys braking time." }), element("span", { text: lead
        ? t("CV brakes earlier in {n} cut-ins (median {lead} s when earlier) and avoids contact where Reactive cannot.", { n: lead.lead.cv.filter((v) => v > 1e-9).length, lead: fmt(lead.median_when_earlier.cv, 1) })
        : t("CV and the trained model react while the car is still changing lanes.") })]),
      element("li", {}, [element("strong", { text: "Real data makes a better forecaster." }), element("span", { text: w
        ? t("1M Waymo windows bring 4 s ADE to {ade} m, {gain}% below CV; on our 7 recorded cut-ins the mean 3 s error is {nn} m against {cv} m for CV.", {
          ade: fmt(top.val_ade_4s.mean, 2), gain, nn: fmt(fx?.mean_ade.nn_waymo, 2), cv: fmt(fx?.mean_ade.cv, 2) })
        : "" })]),
      element("li", {}, [element("strong", { text: "A better forecast is not yet a safer car." }), element("span", { text: "Collision rates on hard cut-ins did not fall with data, and the uncertainty footprint over-brakes because σ is too wide. Calibrate σ and tune the braking operating point next." })]),
    );
    const ua = w?.closed_loop.filter((e) => e.cohort === "primary" && e.uncertainty_scale === 1).sort((a, b) => a.n_train - b.n_train).at(-1);
    const b0 = w?.closed_loop.filter((e) => e.cohort === "boundary" && e.uncertainty_scale === 0).sort((a, b) => a.n_train - b.n_train).at(-1);
    strip.replaceChildren(kpis([
      lead && [`${lead.lead.cv.filter((v) => v > 1e-9).length} / ${lead.lead.cv.length}`, "cut-ins where CV brakes earlier", ENTITY_COLORS.cv],
      w && [`−${gain}%`, "4 s forecast error vs CV (1M windows)", ENTITY_COLORS.nn_waymo],
      b0 && [pct(b0.collision_rate.mean), "hard cut-ins still collide (CV: 20%)", "#c9302c"],
      w && [pct(top.cov_1sigma_lat.mean), "of errors inside ±1σ (target 68%)", "#a87600"],
      ua && [pct(ua.false_brake_rate_on_benign.mean), "NN-UA false braking on benign runs", "#e08a2c"],
    ].filter(Boolean)));
    next.replaceChildren(element("h3", { text: "Next steps" }), element("ul", { className: "sc-steps" }, [
      element("li", { text: "Calibrate σ on held-out data so ±1σ covers about 68% of errors." }),
      element("li", { text: "Sweep the σ scale k and TTC threshold together to pick a braking operating point." }),
      element("li", { text: "Evaluate on more recorded cut-ins, with LiDAR tracks instead of perfect ones." }),
    ]));
    limits.replaceChildren(element("h3", { text: "Limits" }), element("p", { text: t("Controlled synthetic grids and a handful of replayed Waymo clips, not naturalistic crash rates. Seed spread is not traffic uncertainty. Overlapping windows: N is not the number of independent scenes.{extra}", {
      extra: cvTrade?.length ? " " + t("Earlier thresholds also raise CV false braking to {fb}.", { fb: pct(Math.max(...cvTrade.map((r) => r.false_brake_rate))) }) : "",
    }) }));
  }).catch((error) => items.replaceChildren(failed(error)));
  return root;
}
