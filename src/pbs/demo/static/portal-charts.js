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

const COLORS = ["#0969da", "#1a7f37", "#8250df", "#bc4c00", "#cf222e", "#087f8c", "#bf3989"];
export const LABELS = {
  reactive: "Reactive", cv: "CV", ca: "CA", ctrv: "CTRV", oracle: "Oracle",
  never_brake: "No braking", lr: "LR", nn_traj: "NN-Traj", nn_lane: "NN-Lane",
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

const svgNode = (tag, props, value) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, attr] of Object.entries(props)) node.setAttribute(key, key === "aria-label" ? t(attr) : attr);
  if (value != null) node.textContent = t(value);
  return node;
};

export function chart({ title, rows, view = "line", xLabel, yLabel, note, percent = false }) {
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
  const info = element("p", { className: "plot-info", "aria-live": "polite", text: "Hover over or focus a data point to see its value." });
  const color = (key) => COLORS[groups.indexOf(key) % COLORS.length];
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
  function render() {
    const visible = rows.filter((row) => active.has(row.group || "Results") && Number.isFinite(number(row.y)));
    const categorical = view === "bar";
    const keys = [...new Set(visible.map((row) => row.x))];
    const xValues = keys.map(number);
    const xMin = Math.min(...xValues), xMax = Math.max(...xValues);
    const yMin = Math.min(0, ...visible.map((row) => number(row.y)));
    const yMax = Math.max(1, ...visible.map((row) => number(row.y)));
    const pad = { left: 75, top: 25, width: 720, height: 260 };
    const width = 825, height = 365;
    const xPos = (x) => categorical
      ? pad.left + (keys.indexOf(x) + 0.5) * pad.width / keys.length
      : pad.left + (xMax === xMin ? 0.5 : (number(x) - xMin) / (xMax - xMin)) * pad.width;
    const yPos = (y) => pad.top + (yMax - y) * pad.height / ((yMax - yMin) || 1);
    const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": title });
    const text = (x, y, value, attrs = {}) => svg.append(
      svgNode("text", { x, y, class: "axis-text", ...attrs }, value));
    for (let i = 0; i <= 4; i++) {
      const value = yMin + (yMax - yMin) * i / 4;
      const y = yPos(value);
      svg.append(svgNode("line", { x1: pad.left, y1: y, x2: pad.left + pad.width, y2: y, class: "grid-line" }));
      text(pad.left - 12, y + 5, view === "heat" ? fmt(value) : formatted(value), { "text-anchor": "end" });
      if (!categorical) {
        const xValue = xMin + (xMax - xMin) * i / 4;
        text(xPos(xValue), pad.top + pad.height + 23, fmt(xValue), { "text-anchor": "middle" });
      }
    }
    if (categorical) keys.forEach((key) => text(xPos(key), pad.top + pad.height + 23, label(key), { "text-anchor": "middle" }));
    text(pad.left + pad.width / 2, height - 14, xLabel, { "text-anchor": "middle" });
    text(16, pad.top + pad.height / 2, yLabel, {
      "text-anchor": "middle", transform: `rotate(-90 16 ${pad.top + pad.height / 2})`,
    });
    if (view === "line") {
      for (const group of active) {
        const points = visible.filter((row) => (row.group || "Results") === group)
          .sort((left, right) => number(left.x) - number(right.x));
        svg.append(svgNode("polyline", {
          points: points.map((row) => `${xPos(row.x)},${yPos(row.y)}`).join(" "),
          fill: "none", stroke: color(group), "stroke-width": 3, "stroke-linejoin": "round",
        }));
      }
    }
    for (const [index, row] of visible.entries()) {
      const group = row.group || "Results";
      const x = xPos(row.x), y = yPos(row.y);
      const baseline = yPos(0);
      const barWidth = Math.min(36, (pad.width / keys.length) * 0.74 / active.size);
      const groupIndex = [...active].indexOf(group) - (active.size - 1) / 2;
      const attrs = { fill: row.color || color(group), class: "plot-point" };
      // Keep dense charts accessible through the underlying CSV without hundreds of tab stops.
      if (index < 35) attrs.tabindex = "0";
      const point = categorical
        ? svgNode("rect", { ...attrs, x: x + groupIndex * barWidth - barWidth / 2,
          y: Math.min(y, baseline), width: Math.max(1, barWidth - 2), height: Math.max(2, Math.abs(baseline - y)), rx: 2 })
        : svgNode("circle", { ...attrs, cx: x, cy: y, r: view === "heat" ? 9 : 4.5 });
      const describe = row.detail || `${label(group)} · ${label(row.x)} · ${formatted(row.y)}`;
      point.setAttribute("aria-label", describe);
      point.append(svgNode("title", {}, describe));
      point.addEventListener("pointerenter", () => { info.textContent = describe; });
      point.addEventListener("focus", () => { info.textContent = describe; });
      svg.append(point);
    }
    chartArea.replaceChildren(svg);
  }
  render();
  card.append(legend, chartArea, info);
  return card;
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
