/* Showcase slides for the trained trajectory model: what it is, how it scaled with data,
   and a live open-loop forecast player. Python owns every number; this file only draws. */
import { t } from "./portal-i18n.js";
import { ENTITY_COLORS, chart, element, fmt, label } from "./portal-charts.js";
import { car, context, forecast, road, scaleBar, sigma, view } from "./portal-road.js";

const MODEL_LABELS = {
  cv: "Constant velocity (CV)", nn: "NN · synthetic-trained", nn_waymo: "NN · Waymo 1M-trained", nn_lidar: "NN · LiDAR-trained (single)", ensemble: "NN · final ensemble (10 networks)",
};
const SHORT = { cv: "CV", nn: "NN · synthetic", nn_waymo: "NN · Waymo 1M", nn_lidar: "NN · LiDAR", ensemble: "NN · final" };
export const ROAD_COLORS = { cv: "#4f95ff", nn: "#f0b23c", nn_waymo: "#2fd3a8", nn_lidar: "#f6c8ff", ensemble: "#e08cf5" };
const DASH = { cv: [2, 6], nn: [12, 5, 2, 5], nn_waymo: [], nn_lidar: [8, 5], ensemble: [] };
const ORDER = ["cv", "nn", "nn_waymo", "nn_lidar", "ensemble"];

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
    const top = w.scaling.at(-1), E = card.ensemble;
    facts.replaceChildren(
      fact(ck.n_params.toLocaleString(), "parameters per network · 256 wide, 2 residual blocks · every checkpoint uses it"),
      ...(E ? [fact(String(E.training.members), t("networks in the final ensemble, trained on {n} windows (75% Waymo, 25% LiDAR)", { n: E.training.n_train.toLocaleString() }))] : []),
      fact(nLabel(w.selected.n_train), t("Waymo windows in the scaling study ({scenes} scenes)", { scenes: top.scene_count.toLocaleString() })),
      ...(E ? [fact(`${fmt(E.open_loop.waymo.ade_4s, 2)} m`, t("4 s ADE of the final ensemble on {n} frozen Waymo windows (CV {cv} m)", { n: E.open_loop.waymo.n.toLocaleString(), cv: fmt(card.baselines.cv_ade_4s, 2) }))] : []),
      ...(E ? [fact(`${fmt(E.open_loop.lidar.ade_2s, 2)} m`, t("2 s ADE of the final ensemble on {n} LiDAR validation windows", { n: E.open_loop.lidar.n.toLocaleString() }))] : []),
      fact(`${fmt(top.mlp_latency_ms.mean, 2)} ms`, t("per network forward pass in pure NumPy · final ensemble trained on {gpu}", { gpu: E?.training.gpu || ck.gpu_name || "GPU" })),
    );
    const fx = card.fixtures, models = ["cv", "nn_waymo", "nn_lidar", "ensemble"].filter((m) => fx.mean_ade[m] != null);
    chartSlot.replaceChildren(chart({
      title: t("Clean recorded tracks: CV {cv} m · LiDAR single {nl} m · final ensemble {ne} m", {
        cv: fmt(fx.mean_ade.cv, 2), nl: fmt(fx.mean_ade.nn_lidar, 2), ne: fmt(fx.mean_ade.ensemble, 2),
      }),
      note: t("Mean 3 s error on {n} recorded cut-ins with perfect tracks, never used in training. Training on Waymo and LiDAR together brings the ensemble close to the Waymo-only model ({nw} m).", { n: fx.clips.length, nw: fmt(fx.mean_ade.nn_waymo, 2) }),
      view: "bar", xLabel: "Recorded Waymo cut-in", yLabel: "Mean 3 s ADE (m)",
      rows: fx.clips.flatMap((clip, i) => models.map((m) => ({
        x: t("Clip {n}", { n: i + 1 }), y: clip.ade[m], group: m,
        detail: `${t(clip.label)} · ${label(m)} · ${fmt(clip.ade[m], 2)} m`,
      }))),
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
  const S = { data: null, agent: null, i: 0, f: 0, playing: false, shown: { cv: true, nn: false, nn_waymo: true, nn_lidar: false, ensemble: true }, maxAde: 1, maxErr: 3, cam: null };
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
      element("label", { className: "check-field" }, [sigmaToggle, element("span", { text: "σ every 0.5 s" })]),
      legend,
    ]),
    element("div", { className: "forecast-main" }, [
      element("div", { className: "forecast-stage" }, [canvas, note]),
      element("aside", { className: "forecast-panel panel" }, [
        element("h4", {}, [t("Error at this moment"), " ", timeNote]), nowBars,
        element("h4", { text: "Error vs look-ahead" }), curve,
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
      // One camera for the whole clip (as in the demo replay): it follows the target at a fixed
      // scale and a fixed lateral position, so the road never zooms or jumps between frames.
      let ahead = 20, behind = -12, ymin = Infinity, ymax = -Infinity;
      for (const step of S.agent.steps) {
        const [ox, oy] = step.history.at(-1);
        const k = data.ego.t.findIndex((v) => v >= step.t);
        if (k >= 0) behind = Math.min(behind, Math.max(data.ego.x[k] - ox - 4, -45));
        for (const m of data.models) for (const [x, y] of step.models[m].mean) {
          ahead = Math.max(ahead, Math.min(x - ox, 60)); ymin = Math.min(ymin, y); ymax = Math.max(ymax, y);
        }
        ymin = Math.min(ymin, oy); ymax = Math.max(ymax, oy);
      }
      const egoY = data.ego.y; ymin = Math.min(ymin, ...egoY); ymax = Math.max(ymax, ...egoY);
      S.cam = { dx: (ahead + behind) / 2, width: ahead - behind + 8, cy: (ymin + ymax) / 2, height: Math.min(30, ymax - ymin + 7) };
      slider.max = String(S.agent.steps.length - 1);
      drawLegend();
      const models = data.models.filter((m) => S.agent.summary[m].mean_ade != null);
      const max = Math.max(...models.map((m) => S.agent.summary[m].mean_ade)) * 1.1;
      bars(clipBars, models.map((m) => ({ label: label(m), value: S.agent.summary[m].mean_ade, color: ENTITY_COLORS[m] })), max);
      note.textContent = t(data.source.kind === "waymo"
        ? "Recorded Waymo agent · open loop: models only predict; the faded ego does not react"
        : "Synthetic cut-in · open loop: models only predict; the faded ego does not react");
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
    const models = ORDER.filter((m) => S.data.models.includes(m) && S.shown[m]);
    bars(nowBars, models.map((m) => ({ label: label(m), value: step.models[m].ade, color: ENTITY_COLORS[m] })), S.maxAde);
    lookahead(curve, step, models, S.shown, S.maxErr, S.data.dt);
    draw();
  }
  function draw() {
    const d = S.data, step = S.agent.steps[S.i], time = step.t + S.f * d.dt;
    const next = S.agent.steps[Math.min(S.i + 1, S.agent.steps.length - 1)], f = next === step ? 0 : S.f;
    const [c, w, h] = context(canvas);
    if (!w || !h || !S.cam) return;
    const sample = (track, key) => {
      const ts = track.t; let k = ts.findIndex((v) => v > time);
      if (k <= 0) k = k === 0 ? 1 : ts.length - 1;
      const g = Math.max(0, Math.min(1, (time - ts[k - 1]) / ((ts[k] - ts[k - 1]) || 1)));
      return track[key][k - 1] + (track[key][k] - track[key][k - 1]) * g;
    };
    // Forecasts are blended between consecutive 0.1 s decisions so the lines glide with the car.
    const mix = (a, b) => a.map((p, k) => b[k] ? p.map((v, j) => v + (b[k][j] - v) * f) : p);
    const target = [sample(S.agent, "x"), sample(S.agent, "y")], heading = sample(S.agent, "heading");
    const ego = [sample(d.ego, "x"), sample(d.ego, "y")];
    const s = Math.min(w / S.cam.width, h / Math.max(S.cam.height, 11));
    const v = view(w, h, target[0] + S.cam.dx, S.cam.cy, s);
    road(c, v, { lines: d.lane_lines.map((y) => [[v.cx - 400, y], [v.cx + 400, y]]), lane: d.lane_width, mapped: false });
    c.fillStyle = "rgba(233,238,242,.9)";
    step.history.forEach(([x, y], k) => {
      const [px, py] = v.p(x, y);
      c.globalAlpha = 0.25 + 0.75 * k / step.history.length;
      c.beginPath(); c.arc(px, py, 2.8, 0, Math.PI * 2); c.fill();
    });
    c.globalAlpha = 1;
    const origin = target;
    if (step.truth.length) forecast(c, v, origin, mix(step.truth, next.truth), "#e9eef2", { dash: [7, 6], width: 2.4, alpha: 0.9, dot: 3.5 });
    for (const m of ORDER) {
      if (!d.models.includes(m) || !S.shown[m]) continue;
      const e = step.models[m], en = next.models[m], mean = mix(e.mean, en.mean);
      if (sigmaToggle.checked && e.std) {
        const std = mix(e.std, en.std);
        for (let k = 4; k < mean.length; k += 5) {
          const a = mean[k - 1] || origin, dir = Math.atan2(mean[k][1] - a[1], mean[k][0] - a[0]);
          sigma(c, v, mean[k], std[k], dir, ROAD_COLORS[m]);
        }
      }
      forecast(c, v, origin, mean, ROAD_COLORS[m], { dash: DASH[m], width: m === "ensemble" ? 3.8 : 3 });
    }
    // Open loop: the ego never reacts here, so it is drawn as a faded ghost to avoid implying it brakes.
    c.save(); c.globalAlpha = 0.3;
    car(c, v, ...ego, Array.isArray(d.ego.heading) ? sample(d.ego, "heading") : d.ego.heading, { color: "#8fa3b3" });
    c.restore();
    const [gx, gy] = v.p(...ego);
    c.font = "600 12px Inter, system-ui, sans-serif"; c.textAlign = "center"; c.fillStyle = "rgba(201,211,220,.75)";
    c.fillText(t("Ego · not reacting (open loop)"), gx, gy + 2.6 * s + 14);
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
      const models = ORDER.filter((m) => m in fx.mean_ade && m !== "nn");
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
        for (const i of [9, 19, 29]) sigma(c, v, pts[i], [0.25 + i * 0.025, 0.12 + i * 0.012], heading, ROAD_COLORS.ensemble);
        forecast(c, v, [ax, ay], pts, ROAD_COLORS.ensemble, { width: 3.2, dot: 4.5 });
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
