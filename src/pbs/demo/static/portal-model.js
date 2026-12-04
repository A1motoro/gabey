/* Showcase slides for the trained trajectory model: what it is, how it scaled with data,
   and a live open-loop forecast player. Python owns every number; this file only draws. */
import { t } from "./portal-i18n.js";
import { ENTITY_COLORS, chart, element, fmt } from "./portal-charts.js";
import { car, context, forecast, road, scaleBar, sigma, view } from "./portal-road.js";

const MODEL_LABELS = {
  cv: "Constant velocity (CV)", nn: "NN · synthetic-trained", nn_waymo: "NN · Waymo 1M-trained",
};
const SHORT = { cv: "CV", nn: "NN · synthetic", nn_waymo: "NN · Waymo 1M" };
const ROAD_COLORS = { cv: "#4f95ff", nn: "#f0b23c", nn_waymo: "#2fd3a8" };
const DASH = { cv: [2, 6], nn: [12, 5, 2, 5], nn_waymo: [] };
const ORDER = ["cv", "nn", "nn_waymo"];

let cardRequest;
export function modelCard() {
  cardRequest ??= fetch("/api/model").then((response) => {
    if (!response.ok) throw new Error(t("The local server returned HTTP {status}.", { status: response.status }));
    return response.json();
  });
  return cardRequest;
}

const svg = (markup, label) => {
  const holder = element("div", { className: "arch" });
  holder.innerHTML = markup;
  holder.firstElementChild.setAttribute("aria-label", t(label));
  return holder;
};

function architecture() {
  const box = (x, y, w, h, title, sub, accent = "#c9d1d9", fill = "#ffffff") =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="${fill}" stroke="${accent}" stroke-width="1.6"/>` +
    `<text x="${x + 14}" y="${y + 26}" class="arch-title">${t(title)}</text>` +
    (sub ? t(sub).split("\n").map((line, i) => `<text x="${x + 14}" y="${y + 46 + i * 17}" class="arch-sub">${line}</text>`).join("") : "");
  const arrow = (x1, y1, x2, y2) => `<path d="M${x1} ${y1} L${x2} ${y2}" class="arch-arrow" marker-end="url(#arch-head)"/>`;
  const nn = ENTITY_COLORS.nn_waymo;
  return svg(`<svg viewBox="0 0 760 470" role="img">
    <defs><marker id="arch-head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#8c959f"/></marker></defs>
    <text x="0" y="16" class="arch-caption">${t("INPUTS · AGENT FRAME")}</text>
    ${box(0, 30, 190, 92, "Agent history", "10 frames × 6 features\nposition, velocity, heading\n= 60 values")}
    ${box(0, 140, 190, 92, "Lane ahead", "offset, heading, curvature\n+ 7 look-ahead points\n= 20 values")}
    ${arrow(190, 76, 228, 120)}${arrow(190, 186, 228, 140)}
    ${box(232, 82, 150, 96, "Stem", "Linear 80 → 256\nLayerNorm · SiLU", nn, "#eefaf6")}
    ${arrow(382, 130, 412, 130)}
    <rect x="416" y="70" width="150" height="120" rx="10" fill="#eefaf6" stroke="${nn}" stroke-width="1.6"/>
    ${box(424, 78, 150, 120, "Residual block ×2", "h + Linear(SiLU(LN(\n  Linear(h))))\nwidth 256", nn, "#eefaf6")}
    ${arrow(574, 160, 574, 248)}${arrow(500, 198, 380, 262)}
    ${box(250, 262, 210, 78, "Mean head", "Linear 256 → 40 × 2\nΔ correction per step", nn)}
    ${box(500, 262, 210, 78, "σ head", "softplus + 0.05\nclip to [0.05, 5] m", nn)}
    ${box(0, 262, 200, 78, "CV anchor", "constant-velocity path\nfrom the last two frames", ENTITY_COLORS.cv)}
    <circle cx="225" cy="384" r="13" fill="#fff" stroke="#57606a" stroke-width="1.6"/><text x="225" y="389" text-anchor="middle" class="arch-title">+</text>
    ${arrow(100, 340, 214, 378)}${arrow(355, 340, 238, 378)}${arrow(238, 384, 280, 404)}${arrow(605, 340, 605, 396)}
    ${box(282, 392, 230, 64, "Mean path μ", "40 steps · 4 s in (x, y)", "#57606a", "#f6f8fa")}
    ${box(530, 392, 210, 64, "Uncertainty σ", "σ_lon, σ_lat per step", "#57606a", "#f6f8fa")}
    <text x="0" y="420" class="arch-sub">${t("Loss: Smooth-L1 warm-up,")}</text><text x="0" y="437" class="arch-sub">${t("then Gaussian NLL")}</text>
  </svg>`, "Model architecture: history and lane features feed a 256-wide stem and two residual blocks; a mean head corrects the constant-velocity anchor and a σ head outputs uncertainty.");
}

const nLabel = (n) => n >= 1e6 ? `${n / 1e6}M` : n >= 1e3 ? `${n / 1e3}k` : String(n);

/** Slide: architecture, training facts and the recorded data-scaling result. */
export function modelSlide() {
  const facts = element("dl", { className: "facts" }, [element("div", {}, [element("dt", { text: "Loading model card…" })])]);
  const chartSlot = element("div", { className: "model-chart" });
  const root = element("div", { className: "model-slide" }, [
    element("div", { className: "model-left" }, [architecture(), facts]), chartSlot,
  ]);
  modelCard().then((card) => {
    const ck = card.checkpoints.nn_waymo || card.checkpoints.nn;
    const w = card.waymo;
    if (!w) {
      facts.replaceChildren(fact(ck.n_params.toLocaleString(), "parameters · synthetic-trained checkpoint"));
      chartSlot.replaceChildren(element("p", { className: "empty panel", text: "The recorded Waymo scaling study (artifacts/waymo_scaling_million) is not in this checkout." }));
      return;
    }
    const top = w.scaling.at(-1);
    facts.replaceChildren(
      fact(ck.n_params.toLocaleString(), "parameters · 256 wide, 2 residual blocks"),
      fact(nLabel(w.selected.n_train), t("training windows from {scenes} Waymo scenes", { scenes: top.scene_count.toLocaleString() })),
      fact(`${w.processed_gb} GB`, t("WOMD v1.2 processed ({shards} shards)", { shards: w.processed_shards })),
      fact(`${w.protocol.epochs_warmup} + ${w.protocol.epochs_nll}`, t("epochs: Smooth-L1 warm-up + Gaussian NLL · batch {batch}", { batch: w.protocol.batch_size })),
      fact(`${fmt(w.selected.validation_ade_4s, 2)} m`, t("4 s ADE on {count} held-out windows", { count: w.validation_windows.toLocaleString() })),
      fact(`${fmt(top.mlp_latency_ms.mean, 2)} ms`, t("per forward pass in pure NumPy · trained on {gpu}", { gpu: ck.gpu_name || "GPU" })),
    );
    const cv = card.baselines.cv_ade_4s, synth = card.baselines.synthetic_nn_ade_4s;
    chartSlot.replaceChildren(chart({
      title: t("Forecast error falls as real data grows · {gain}% below CV at 1M", {
        gain: Math.round((1 - top.val_ade_4s.mean / cv) * 100),
      }),
      note: t("4 s ADE on the frozen validation set ({windows} windows, {scenes} scenes). Mean of {seeds} training seeds; seed SD ≤ {sd} m.", {
        windows: w.validation_windows.toLocaleString(), scenes: w.validation_scenes, seeds: top.seeds,
        sd: fmt(Math.max(...w.scaling.map((s) => s.val_ade_4s.std)), 2),
      }),
      view: "line", xLabel: "Training windows (log scale)", yLabel: "ADE over 4 s (m)",
      xTicks: [3, 4, 5, 6], xFormat: (v) => nLabel(10 ** v), yDomain: [0, 2.75],
      rows: w.scaling.map((s) => ({
        x: Math.log10(s.n_train), y: s.val_ade_4s.mean, group: "nn_waymo",
        detail: t("{n} windows · ADE {ade} m ± {sd}", { n: nLabel(s.n_train), ade: fmt(s.val_ade_4s.mean, 3), sd: fmt(s.val_ade_4s.std, 3) }),
      })),
      refs: [
        { y: cv, label: t("Constant velocity {value} m", { value: fmt(cv, 2) }), color: ENTITY_COLORS.cv },
        { y: synth, label: t("NN trained on synthetic data {value} m", { value: fmt(synth, 2) }), color: ENTITY_COLORS.nn },
      ],
    }));
  }).catch((error) => facts.replaceChildren(fact("—", error.message)));
  return root;
}

function fact(value, text) {
  return element("div", {}, [element("dt", { text: value }), element("dd", { text })]);
}

/* ---------- Live open-loop forecast player ---------- */

function bars(container, values, max, unit = " m") {
  const finite = values.filter((v) => v.value != null);
  const best = finite.length > 1 ? Math.min(...finite.map((v) => v.value)) : null;
  container.replaceChildren(...values.map((v) => element("div", { className: "bar-row" + (v.value === best ? " best" : "") }, [
    element("span", { text: v.label }),
    element("div", { className: "bar-track" }, [Object.assign(element("i"), {
      style: `width:${v.value == null ? 0 : Math.min(100, (v.value / max) * 100)}%;background:${v.color}`,
    })]),
    element("output", { text: v.value == null ? "—" : `${fmt(v.value, 2)}${unit}` }),
  ])));
}

function lookahead(container, step, models, shown, maxErr, dt) {
  const box = container.getBoundingClientRect();
  const W = Math.max(240, box.width), H = Math.max(120, box.height || 150);
  const pad = { l: 34, r: 10, t: 8, b: 22 };
  const x = (s) => pad.l + (s / 3) * (W - pad.l - pad.r), y = (e) => H - pad.b - (e / maxErr) * (H - pad.t - pad.b);
  const ticks = [0, maxErr / 2, maxErr];
  let out = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${t("Forecast error against look-ahead time")}">`;
  for (const v of ticks) out += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y(v)}" y2="${y(v)}" class="grid-line"/><text x="${pad.l - 6}" y="${y(v) + 4}" text-anchor="end" class="axis-text">${fmt(v, 1)} m</text>`;
  for (const s of [0, 1, 2, 3]) out += `<text x="${x(s)}" y="${H - 5}" text-anchor="middle" class="axis-text">${s} s</text>`;
  for (const m of models) {
    if (!shown[m]) continue;
    const errors = step.models[m].errors;
    if (!errors.length) continue;
    const d = errors.map((e, i) => `${i ? "L" : "M"}${x((i + 1) * dt).toFixed(1)} ${y(Math.min(e, maxErr)).toFixed(1)}`).join("");
    out += `<path d="${d}" fill="none" stroke="${ENTITY_COLORS[m]}" stroke-width="2.6" stroke-linecap="round" stroke-dasharray="${DASH[m].join(" ")}"/>`;
  }
  container.innerHTML = out + "</svg>";
}

/** Slide: replay a Waymo or synthetic cut-in and run every forecaster at each 0.1 s step. */
export function forecastSlide() {
  const S = { data: null, agent: null, i: 0, f: 0, playing: false, shown: { cv: true, nn: true, nn_waymo: true }, maxAde: 1, maxErr: 3 };
  const scene = element("select", { "aria-label": "Forecast scene" });
  const sigmaToggle = element("input", { type: "checkbox", checked: "" });
  const canvas = element("canvas", { className: "forecast-canvas", "aria-label": "Overhead view: observed history, the true future and each model's forecast" });
  const legend = element("div", { className: "forecast-legend" });
  const note = element("p", { className: "forecast-note" });
  const nowBars = element("div", { className: "bars" });
  const clipBars = element("div", { className: "bars" });
  const allBars = element("div", { className: "bars" });
  const allNote = element("p", { className: "muted small" });
  const curve = element("div", { className: "lookahead" });
  const timeNote = element("small");
  const play = element("button", { type: "button", className: "primary play", text: "Play" });
  const slider = element("input", { type: "range", min: "0", max: "1", value: "0", "aria-label": "Forecast time" });
  const clock = element("output", { className: "timecode", text: "0.0 s" });
  const speed = element("select", { "aria-label": "Playback speed" }, [["0.5", "0.5×"], ["1", "1×"], ["2", "2×"]]
    .map(([value, text]) => element("option", { value, text })));
  speed.value = "1";
  const root = element("div", { className: "forecast-slide" }, [
    element("div", { className: "forecast-toolbar" }, [
      element("label", { className: "select-field" }, [element("span", { text: "Scene" }), scene]),
      element("label", { className: "check-field" }, [sigmaToggle, element("span", { text: "Show σ ellipses" })]),
      legend,
    ]),
    element("div", { className: "forecast-main" }, [
      element("div", { className: "forecast-stage" }, [canvas, note]),
      element("aside", { className: "forecast-panel panel" }, [
        element("h4", {}, [t("Error at this moment"), " ", timeNote]), nowBars,
        element("h4", { text: "Error vs look-ahead" }), curve,
        element("h4", { text: "This clip · mean 3 s ADE" }), clipBars,
        element("h4", { text: "All Waymo cut-in fixtures · mean 3 s ADE" }), allBars, allNote,
      ]),
    ]),
    element("div", { className: "forecast-transport playback-controls" }, [play, slider, clock, speed]),
  ]);

  const label = (m) => t(SHORT[m]);
  function drawLegend() {
    legend.replaceChildren(
      element("span", { className: "legend-key truth" }, [element("i"), t("True future")]),
      ...ORDER.filter((m) => S.data.models.includes(m)).map((m) => {
        const button = element("button", { type: "button", "aria-pressed": String(S.shown[m]), style: `--series:${ENTITY_COLORS[m]}` },
          [element("i", { className: `key-${m}` }), t(MODEL_LABELS[m])]);
        button.addEventListener("click", () => { S.shown[m] = !S.shown[m]; button.setAttribute("aria-pressed", String(S.shown[m])); update(); });
        return button;
      }));
  }
  async function load() {
    S.playing = false;
    note.textContent = t("Running the models…");
    try {
      const response = await fetch("/api/forecast", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_id: scene.value }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error);
      S.data = data; S.agent = data.agents[0]; S.i = 0; S.f = 0;
      let maxAde = 0.5, maxErr = 1;
      for (const step of S.agent.steps) for (const m of data.models) {
        maxAde = Math.max(maxAde, step.models[m].ade ?? 0);
        maxErr = Math.max(maxErr, ...step.models[m].errors);
      }
      S.maxAde = maxAde; S.maxErr = Math.min(8, Math.ceil(maxErr));
      slider.max = String(S.agent.steps.length - 1);
      drawLegend();
      const models = data.models.filter((m) => S.agent.summary[m].mean_ade != null);
      const max = Math.max(...models.map((m) => S.agent.summary[m].mean_ade)) * 1.1;
      bars(clipBars, models.map((m) => ({ label: label(m), value: S.agent.summary[m].mean_ade, color: ENTITY_COLORS[m] })), max);
      note.textContent = t(data.source.kind === "waymo"
        ? "Recorded Waymo agent · open loop: forecasts never see the future, ego shown cruising"
        : "Synthetic cut-in · open loop: forecasts never see the future, ego shown cruising");
    } catch (error) {
      note.textContent = error.message;
    }
    update();
  }
  function update() {
    if (!S.data || !root.isConnected) return;
    const step = S.agent.steps[S.i];
    play.textContent = t(S.playing ? "Pause" : "Play");
    slider.value = String(S.i);
    clock.textContent = `${fmt(step.t + S.f * S.data.dt, 1)} / ${fmt(S.agent.steps.at(-1).t, 1)} s`;
    timeNote.textContent = t("t = {time} s · {truth} s of truth", { time: fmt(step.t, 1), truth: fmt(step.truth.length * S.data.dt, 1) });
    const models = ORDER.filter((m) => S.data.models.includes(m));
    bars(nowBars, models.map((m) => ({ label: label(m), value: step.models[m].ade, color: ENTITY_COLORS[m] })), S.maxAde);
    lookahead(curve, step, models, S.shown, S.maxErr, S.data.dt);
    draw();
  }
  function draw() {
    const d = S.data, step = S.agent.steps[S.i], time = step.t + S.f * d.dt;
    const [c, w, h] = context(canvas);
    if (!w || !h) return;
    const sample = (track, key) => {
      const ts = track.t; let k = ts.findIndex((v) => v > time);
      if (k <= 0) k = k === 0 ? 1 : ts.length - 1;
      const f = Math.max(0, Math.min(1, (time - ts[k - 1]) / ((ts[k] - ts[k - 1]) || 1)));
      return track[key][k - 1] + (track[key][k] - track[key][k - 1]) * f;
    };
    const target = [sample(S.agent, "x"), sample(S.agent, "y")], heading = sample(S.agent, "heading");
    const ego = [sample(d.ego, "x"), sample(d.ego, "y")];
    // Keep the ego, the target and the 3 s forecast in frame.
    const left = Math.min(ego[0], target[0]) - 6, right = Math.max(ego[0], target[0]) + 34;
    const s = Math.min(w / Math.max(44, right - left), h / 13.5);
    const v = view(w, h, (left + right) / 2, (target[1] + ego[1]) / 2, s);
    road(c, v, { lines: d.lane_lines.map((y) => [[v.cx - 300, y], [v.cx + 300, y]]), lane: d.lane_width, mapped: false });
    c.fillStyle = "rgba(233,238,242,.9)";
    step.history.forEach(([x, y], k) => {
      const [px, py] = v.p(x, y);
      c.globalAlpha = 0.25 + 0.75 * k / step.history.length;
      c.beginPath(); c.arc(px, py, 2.8, 0, Math.PI * 2); c.fill();
    });
    c.globalAlpha = 1;
    const origin = step.history.at(-1);
    if (step.truth.length) forecast(c, v, origin, step.truth, "#e9eef2", { dash: [7, 6], width: 2.4, alpha: 0.9, dot: 3.5 });
    for (const m of ORDER) {
      if (!d.models.includes(m) || !S.shown[m]) continue;
      const e = step.models[m];
      if (sigmaToggle.checked && e.std) for (const k of [9, 19, 29]) if (e.mean[k]) sigma(c, v, e.mean[k], e.std[k], heading, ROAD_COLORS[m]);
      forecast(c, v, origin, e.mean, ROAD_COLORS[m], { dash: DASH[m], width: m === "nn_waymo" ? 3.8 : 3 });
    }
    car(c, v, ...ego, d.ego.heading, { color: "#2f6f9c", label: t("Ego") });
    car(c, v, ...target, heading, { color: "#a5b1bc", label: t("Target"), halo: "rgba(233,238,242,.35)" });
    scaleBar(c, v);
  }
  function toggle() {
    if (!S.data) return;
    if (S.i >= S.agent.steps.length - 1) { S.i = 0; S.f = 0; }
    S.playing = !S.playing;
    if (S.playing) requestAnimationFrame(tick);
    update();
  }
  let last = null;
  function tick(stamp) {
    if (!S.playing || !root.isConnected) { last = null; return; }
    if (last != null) {
      S.f += Math.min(0.1, (stamp - last) / 1000) * Number(speed.value) / S.data.dt;
      while (S.f >= 1) { S.f -= 1; S.i += 1; }
      if (S.i >= S.agent.steps.length - 1) { S.i = S.agent.steps.length - 1; S.f = 0; S.playing = false; }
      update();
    }
    last = stamp;
    requestAnimationFrame(tick);
  }
  play.addEventListener("click", toggle);
  slider.addEventListener("input", () => { S.playing = false; S.i = Number(slider.value); S.f = 0; update(); });
  sigmaToggle.addEventListener("change", update);
  scene.addEventListener("change", load);
  const keys = (event) => {
    if (!root.isConnected) { document.removeEventListener("keydown", keys); return; }
    if (event.key === " " && !event.target.closest?.("input,select,textarea,button")) { event.preventDefault(); toggle(); }
  };
  document.addEventListener("keydown", keys);
  new ResizeObserver(() => update()).observe(canvas);

  modelCard().then((card) => {
    const entries = Object.entries(card.scenes);
    for (const [value, text] of entries) scene.append(element("option", { value, text }));
    const preferred = entries.find(([key]) => key.startsWith("waymo:") && /hazardous/.test(card.scenes[key]));
    scene.value = (preferred || entries[0])[0];
    const fx = card.fixtures;
    if (fx?.clips.length) {
      const models = ORDER.filter((m) => m in fx.mean_ade);
      bars(allBars, models.map((m) => ({ label: label(m), value: fx.mean_ade[m], color: ENTITY_COLORS[m] })),
        Math.max(...Object.values(fx.mean_ade)) * 1.1);
      allNote.textContent = t("Lowest error per clip: {wins} · {count} clips", {
        count: fx.clips.length, wins: models.map((m) => `${label(m)} ${fx.wins[m]}`).join(" · "),
      });
    }
    load();
  }).catch((error) => { note.textContent = error.message; });
  return root;
}

/** Decorative title animation: a cut-in, the learned forecast and the ego braking early. */
export function heroCanvas() {
  const canvas = element("canvas", { className: "hero-canvas", "aria-hidden": "true" });
  let start = null;
  const frame = (stamp) => {
    if (!canvas.isConnected) { if (start !== null) return; requestAnimationFrame(frame); return; }
    start ??= stamp;
    const time = ((stamp - start) / 1000) % 7;
    const [c, w, h] = context(canvas);
    if (w && h) {
      const lane = 3.5, s = Math.min(w / 40, h / 9.5);
      const tb = 1.4, tEnd = tb + 5 / 3;
      const egoX = time < tb ? 15 * time : time < tEnd ? 21 + 15 * (time - tb) - 1.5 * (time - tb) ** 2
        : 21 + 25 - 1.5 * (5 / 3) ** 2 + 10 * (time - tEnd);
      const v = view(w, h, egoX + (w * 0.16) / s, lane * 0.5, s);
      road(c, v, { lines: [-lane / 2, lane / 2, lane * 1.5].map((y) => [[v.cx - 200, y], [v.cx + 200, y]]), lane, mapped: false });
      const lat = (tt) => { const m = Math.min(1, Math.max(0, (tt - 1.2) / 3)); return lane * (1 - m * m * (3 - 2 * m)); };
      const ax = 22 + 10.5 * time, ay = lat(time);
      const heading = Math.atan2(lat(time + 0.05) - lat(time), 0.525);
      const pts = Array.from({ length: 30 }, (_, k) => [22 + 10.5 * (time + (k + 1) * 0.1), lat(time + (k + 1) * 0.1)]);
      if (time > 0.4) {
        for (const i of [9, 19, 29]) sigma(c, v, pts[i], [0.25 + i * 0.025, 0.12 + i * 0.012], heading, ROAD_COLORS.nn_waymo);
        forecast(c, v, [ax, ay], pts, ROAD_COLORS.nn_waymo, { width: 3.2, dot: 4.5 });
      }
      car(c, v, ax, ay, heading, { color: "#8a96a2", label: t("Cut-in") });
      car(c, v, egoX, 0, 0, { color: "#2f6f9c", label: t("Ego"),
        brake: time > tb && time < tEnd ? "hard" : time > 0.8 && time <= tb ? "soft" : "off" });
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  return canvas;
}
