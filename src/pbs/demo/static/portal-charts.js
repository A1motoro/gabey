import { language, t } from "./portal-i18n.js";

export function element(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "text") node.textContent = t(value);
    else if (key === "className") node.className = value;
    else node.setAttribute(key, key === "aria-label" || key === "placeholder" || key === "alt" ? t(value) : value);
  }
  node.append(...children.map((child) => t(child)));
  return node;
}

export function csv(text) {
  const records = [];
  let row = [], value = "", quoted = false;
  for (let index = 0; index <= text.length; index++) {
    const char = text[index] ?? "\n";
    if (char === '"') {
      if (quoted && text[index + 1] === '"') {
        value += char;
        index++;
      } else quoted = !quoted;
    } else if (!quoted && (char === "," || char === "\n")) {
      row.push(value.replace(/\r$/, ""));
      value = "";
      if (char === "\n") {
        if (row.some(Boolean)) records.push(row);
        row = [];
      }
    } else value += char;
  }
  const header = (records.shift() || []).map((name) => name.replace(/^\uFEFF/, ""));
  return records.map((record) => Object.fromEntries(header.map((name, i) => [name, record[i]])));
}

// Entity colours are fixed so a system keeps its colour on every slide (validated for CVD).
export const ENTITY_COLORS = {
  reactive: "#d0561b", cv: "#1f6fd1", nn_waymo: "#00876e", nn: "#a87600", nn_lane: "#a87600",
  nn_traj: "#7a5a12", nn_ua: "#a87600", nn_waymo_ua: "#005446", nn_lidar: "#c98ad8", nn_lidar_ua: "#c98ad8", ensemble: "#9b2fae", ensemble_ua: "#5f1f73", ensemble_total: "#b98bc7", run3: "#b3a6bd", cv_p90: "#8fb6ea", ca: "#7a4fd0", ctrv: "#c2378a", oracle: "#4a5562", lr: "#6b7d1a",
  never_brake: "#8c959f",
  "Collision": "#c9302c", "Front collision": "#c9302c", "Hazardous": "#c9302c", both_collision: "#c9302c",
  "Collision avoided": "#1a7f37", "Collision-free": "#1a7f37", tie_safe: "#1a7f37",
  "No braking needed": "#b3bac2", "Late contact": "#e08a2c", "Rear collision": "#7a4fd0",
  "False braking": "#a87600", predict_safety: "#00876e", reactive_safety: "#d0561b",
  predict_control_margin: "#1f6fd1", reactive_control_margin: "#e08a5c", tradeoff: "#a87600",
  both: "#1a7f37", predictive_only: "#1f6fd1", reactive_only: "#d0561b", neither: "#8c959f",
  "Ground truth": "#4a5562", "LiDAR observations": "#00876e",
};
const FALLBACK = ["#1f6fd1", "#d0561b", "#00876e", "#a87600", "#7a4fd0", "#c2378a", "#4a5562"];
const DASHES = { reactive: "7 5", cv: "2 5", oracle: "10 4 2 4", nn: "12 4 2 4", nn_lane: "12 4 2 4", nn_traj: "4 3", nn_waymo_ua: "7 4", nn_lidar_ua: "7 4", ensemble_ua: "7 4", cv_p90: "2 5" };

export const LABELS = {
  reactive: "Reactive", cv: "CV", ca: "CA", ctrv: "CTRV", oracle: "Oracle",
  never_brake: "No braking", lr: "LR", nn_traj: "NN-Traj", nn_lane: "NN-Lane",
  nn: "NN · synthetic", nn_ua: "NN-UA · synthetic", nn_waymo: "NN · Waymo 1M", nn_waymo_ua: "NN-UA · Waymo", nn_lidar: "NN · LiDAR (single)", ensemble: "NN · final ensemble", ensemble_ua: "NN-UA · final ensemble", ensemble_total: "NN-UA · ensemble, total σ", run3: "Run 3 · no WOMD", nn_lidar_ua: "NN-UA · LiDAR (single)", cv_p90: "CV · worst 10%",
  cut_in: "Cut-in", lead_brake: "Lead vehicle braking", crossing: "Crossing", control: "Control",
  dangerous: "Hazardous", benign: "No braking needed", late_contact: "Late contact",
  both: "Both brake", neither: "Neither brakes", predictive_only: "Only prediction brakes",
  reactive_only: "Only Reactive brakes", tie_safe: "Both safe, comparable",
  predict_safety: "Only prediction avoids contact", reactive_safety: "Only Reactive avoids contact",
  both_collision: "Both collide", predict_control_margin: "Predictive control advantage",
  reactive_control_margin: "Reactive control advantage", tradeoff: "Metrics trade off",
};

export const label = (key) => t(LABELS[key] || key);
export const number = (value) => value === "" || value == null ? NaN : Number(value);
export const truth = (value) => String(value).toLowerCase() === "true";
export const fmt = (value, digits = 2) => Number.isFinite(number(value))
  ? Number(value).toLocaleString(language, { maximumFractionDigits: digits })
  : "—";

const SVG = "http://www.w3.org/2000/svg";
const svgNode = (tag, props, value) => {
  const node = document.createElementNS(SVG, tag);
  for (const [key, attr] of Object.entries(props)) node.setAttribute(key, key === "aria-label" ? t(attr) : attr);
  if (value != null) node.textContent = t(value);
  return node;
};

/** Round tick values covering [lo, hi]; returns {ticks, lo, hi}. */
/** Tick text with just enough decimals to tell neighbouring ticks apart. */
function tickText(value, ticks) {
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 1;
  const digits = Math.max(0, Math.min(6, -Math.floor(Math.log10(step || 1) + 1e-9) + (step / 10 ** Math.floor(Math.log10(step || 1)) % 1 ? 1 : 0)));
  return Number(value).toLocaleString(language, { minimumFractionDigits: 0, maximumFractionDigits: digits });
}

export function niceTicks(lo, hi, count = 5) {
  if (!(hi > lo)) hi = lo + 1;
  const raw = (hi - lo) / count, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw) || power * 10;
  const start = Math.floor(lo / step + 1e-9) * step, end = Math.ceil(hi / step - 1e-9) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 1e-6; v += step) ticks.push(Number(v.toFixed(10)));
  return { ticks, lo: start, hi: end };
}

export function chart({ title, rows, view = "line", xLabel, yLabel, note, percent = false, refs = [], xTicks, xFormat, yDomain }) {
  const card = element("section", { className: "panel chart-card" });
  card.append(element("h3", { text: title }), element("p", { className: "muted chart-note", text: note || "" }));
  rows = rows.filter((row) => Number.isFinite(number(row.y)));
  if (!rows.length) {
    card.append(element("p", { text: "This run produced no data for this chart." }));
    return card;
  }
  const groups = [...new Set(rows.map((row) => row.group || "Results"))];
  const active = new Set(groups);
  const legend = element("div", { className: "legend", "aria-label": "Show Data Series" });
  const chartArea = element("div", { className: "plot" });
  const tip = element("div", { className: "chart-tip", role: "status", "aria-live": "polite", hidden: "" });
  const info = element("p", { className: "plot-info", "aria-live": "polite", text: "Hover over or focus a data point to see its value." });
  const color = (key) => ENTITY_COLORS[key] || FALLBACK[groups.indexOf(key) % FALLBACK.length];
  if (groups.length > 1) {
    groups.forEach((group) => {
      const swatch = element("span", { className: "swatch", style: `--series:${color(group)}` });
      const button = element("button", { type: "button", "aria-pressed": "true" }, [swatch, label(group)]);
      button.addEventListener("click", () => {
        if (active.has(group) && active.size === 1) return;
        if (active.has(group)) active.delete(group);
        else active.add(group);
        button.setAttribute("aria-pressed", String(active.has(group)));
        render();
      });
      legend.append(button);
    });
  }
  const formatted = (val) => `${fmt(val)}${percent ? "%" : ""}`;
  function describe(text, event) {
    info.textContent = text;
    if (!event) return;
    const box = chartArea.getBoundingClientRect();
    tip.textContent = text;
    tip.hidden = false;
    const x = event.clientX - box.left, y = event.clientY - box.top;
    tip.style.left = Math.min(box.width - tip.offsetWidth - 4, Math.max(4, x + 14)) + "px";
    tip.style.top = Math.max(4, y - tip.offsetHeight - 10) + "px";
  }
  function render() {
    const visible = rows.filter((row) => active.has(row.group || "Results") && Number.isFinite(number(row.y)));
    const box = chartArea.getBoundingClientRect();
    const width = Math.max(320, Math.round(box.width || 760));
    const height = Math.max(200, Math.round(box.height > 80 ? box.height : Math.min(420, width * .44)));
    const categorical = view === "bar";
    const lineLabels = view === "line" && active.size > 1 && active.size <= 5 && width > 520;
    // Text is sized in rem so it scales with the slide; pads follow the root font size.
    const fs = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16, u = fs / 16;
    const pad = { left: 66 * u, right: lineLabels ? 136 * u : 18 * u, top: 16 * u, bottom: 62 * u };
    const plotW = width - pad.left - pad.right, plotH = height - pad.top - pad.bottom;
    const keys = categorical ? [...new Set(visible.map((row) => row.x))] : null;
    const xs = visible.map((row) => number(row.x));
    const xScale = categorical ? null : xTicks
      ? { ticks: xTicks, lo: Math.min(...xTicks), hi: Math.max(...xTicks) }
      : niceTicks(Math.min(...xs), Math.max(...xs), Math.max(3, Math.round(plotW / 130)));
    const ys = visible.map((row) => number(row.y)).concat(refs.map((ref) => ref.y));
    const yScale = niceTicks(yDomain?.[0] ?? Math.min(0, ...ys), yDomain?.[1] ?? Math.max(percent ? 1 : 1e-9, ...ys),
      Math.max(3, Math.round(plotH / 70)));
    if (view === "heat") {
      // A grid of cells: snap the axes to the sampled values instead of round ticks.
      const ux = [...new Set(xs)].sort((a, b) => a - b), uy = [...new Set(visible.map((row) => number(row.y)))].sort((a, b) => a - b);
      const sx = ux.length > 1 ? Math.min(...ux.slice(1).map((v, i) => v - ux[i])) : 1;
      const sy = uy.length > 1 ? Math.min(...uy.slice(1).map((v, i) => v - uy[i])) : 1;
      Object.assign(xScale, { lo: ux[0] - sx / 2, hi: ux.at(-1) + sx / 2, cell: sx });
      Object.assign(yScale, { lo: uy[0] - sy / 2, hi: uy.at(-1) + sy / 2, cell: sy,
        ticks: niceTicks(uy[0], uy.at(-1), 5).ticks.filter((v) => v >= uy[0] - 1e-9 && v <= uy.at(-1) + 1e-9) });
      xScale.ticks = niceTicks(ux[0], ux.at(-1), Math.max(3, Math.round(plotW / 110))).ticks.filter((v) => v >= ux[0] - 1e-9 && v <= ux.at(-1) + 1e-9);
    }
    const xPos = (x) => categorical
      ? pad.left + (keys.indexOf(x) + 0.5) * plotW / keys.length
      : pad.left + (number(x) - xScale.lo) / ((xScale.hi - xScale.lo) || 1) * plotW;
    const yPos = (y) => pad.top + (yScale.hi - y) * plotH / ((yScale.hi - yScale.lo) || 1);
    const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "group", "aria-label": title });
    const text = (x, y, value, attrs = {}) => svg.append(svgNode("text", { x, y, class: "axis-text", ...attrs }, value));
    for (const value of yScale.ticks) {
      const y = yPos(value);
      if (y < pad.top - 1 || y > pad.top + plotH + 1) continue;
      svg.append(svgNode("line", { x1: pad.left, y1: y, x2: pad.left + plotW, y2: y, class: value === 0 ? "zero-line" : "grid-line" }));
      text(pad.left - 10 * u, y + 5 * u, tickText(value, yScale.ticks) + (percent && view !== "heat" ? "%" : ""), { "text-anchor": "end" });
    }
    if (categorical) {
      const step = plotW / keys.length;
      keys.forEach((key) => {
        const words = String(t(label(key)));
        const cw = 8.6 * u, fits = words.length * cw < step;
        text(xPos(key), pad.top + plotH + 24 * u, fits ? words : words.slice(0, Math.max(4, Math.floor(step / cw) - 1)) + "…",
          { "text-anchor": "middle" });
      });
    } else {
      for (const value of xScale.ticks) {
        text(xPos(value), pad.top + plotH + 24 * u, xFormat ? xFormat(value) : tickText(value, xScale.ticks), { "text-anchor": "middle" });
      }
    }
    text(pad.left + plotW / 2, height - 10 * u, xLabel, { "text-anchor": "middle", class: "axis-title" });
    text(16 * u, pad.top + plotH / 2, yLabel, {
      "text-anchor": "middle", class: "axis-title", transform: `rotate(-90 ${16 * u} ${pad.top + plotH / 2})`,
    });
    for (const ref of refs) {
      const y = yPos(ref.y);
      svg.append(svgNode("line", { x1: pad.left, y1: y, x2: pad.left + plotW, y2: y, class: "ref-line", stroke: ref.color || "#59636e" }));
      text(pad.left + plotW - 4, y - 7 * u, ref.label, { "text-anchor": "end", class: "ref-text" });
    }
    const series = (group) => visible.filter((row) => (row.group || "Results") === group)
      .sort((left, right) => number(left.x) - number(right.x));
    const endLabels = [];
    if (view === "line" || view === "scatter") {
      for (const group of active) {
        const points = series(group);
        if (points.length < 2) continue;
        svg.append(svgNode("polyline", {
          points: points.map((row) => `${xPos(row.x)},${yPos(row.y)}`).join(" "),
          fill: "none", stroke: color(group), "stroke-width": view === "line" ? 2.6 : 1.4,
          opacity: view === "line" ? 1 : .45, "stroke-linejoin": "round", "stroke-linecap": "round",
          "stroke-dasharray": view === "line" ? DASHES[group] || "" : "",
        }));
        if (lineLabels) {
          const last = points.at(-1);
          endLabels.push({ x: xPos(last.x) + 8, y: yPos(last.y) + 4, group });
        }
      }
    }
    // Direct labels at line ends, nudged apart so equal end values stay readable.
    endLabels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < endLabels.length; i++) endLabels[i].y = Math.max(endLabels[i].y, endLabels[i - 1].y + 18 * u);
    for (const item of endLabels) {
      svg.append(svgNode("text", { x: item.x, y: item.y, class: "direct-label", fill: color(item.group) }, label(item.group)));
    }
    const crowded = view === "line" && visible.length / Math.max(1, active.size) > 24;
    const barWidth = categorical ? Math.min(72, (plotW / keys.length) * 0.7 / active.size) : 0;
    const baseline = yPos(Math.max(yScale.lo, 0));
    for (const [index, row] of visible.entries()) {
      const group = row.group || "Results";
      const x = xPos(row.x), y = yPos(number(row.y));
      const single = groups.length === 1 && categorical && ENTITY_COLORS[row.x];
      const attrs = { fill: row.color || (single ? ENTITY_COLORS[row.x] : color(group)), class: "plot-point" };
      if (index < 35) attrs.tabindex = "0";
      let point;
      if (categorical) {
        const groupIndex = [...active].indexOf(group) - (active.size - 1) / 2;
        const top = Math.min(y, baseline), h = Math.max(2, Math.abs(baseline - y));
        point = svgNode("path", { ...attrs, d: roundedBar(x + groupIndex * barWidth - barWidth / 2 + 1, top, Math.max(1, barWidth - 2), h, Math.min(4, barWidth / 3)) });
        if (visible.length <= 18 && barWidth > formatted(row.y).length * 8 * u + 2) {
          svg.append(svgNode("text", { x: x + groupIndex * barWidth, y: top - 6, class: "bar-value", "text-anchor": "middle" }, formatted(row.y)));
        }
      } else if (view === "heat") {
        const cw = Math.max(3, xScale.cell / (xScale.hi - xScale.lo) * plotW - 3);
        const ch = Math.max(3, yScale.cell / (yScale.hi - yScale.lo) * plotH - 3);
        point = svgNode("rect", { ...attrs, x: x - cw / 2, y: y - ch / 2, width: cw, height: ch, rx: Math.min(4, cw / 4) });
      } else if (crowded) {
        point = svgNode("circle", { ...attrs, cx: x, cy: y, r: 7, fill: "transparent" });
      } else {
        point = svgNode("circle", { ...attrs, cx: x, cy: y, r: view === "scatter" ? 6 : 4.5, stroke: "var(--chart-surface)", "stroke-width": 2 });
      }
      const text = row.detail || `${label(group)} · ${categorical ? label(row.x) : xFormat ? xFormat(row.x) : fmt(row.x)} · ${formatted(row.y)}`;
      point.setAttribute("aria-label", text);
      point.append(svgNode("title", {}, text));
      point.addEventListener("pointerenter", (event) => describe(text, event));
      point.addEventListener("pointerleave", () => { tip.hidden = true; });
      point.addEventListener("focus", () => describe(text));
      svg.append(point);
    }
    chartArea.replaceChildren(svg, tip);
  }
  new ResizeObserver(() => { if (chartArea.isConnected) render(); }).observe(chartArea);
  render();
  card.append(legend, chartArea, info);
  return card;
}

function roundedBar(x, y, w, h, r) {
  r = Math.min(r, h, w / 2);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

export function selectField(title, values, initial, onChange) {
  const input = element("select");
  for (const [value, display] of values) input.append(element("option", { value, text: display }));
  input.value = initial;
  input.addEventListener("change", () => onChange(input.value));
  return element("label", { className: "select-field" }, [element("span", { text: title }), input]);
}

export function metrics(entries) {
  return element("dl", { className: "metrics" }, entries.map(([name, value]) => element("div", {}, [
    element("dt", { text: name }), element("dd", { text: value ?? "—" }),
  ])));
}
