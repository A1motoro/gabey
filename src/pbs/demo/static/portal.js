import { language, switchLanguage, t } from "./portal-i18n.js";
import { element } from "./portal-charts.js";
import { readLiveGrid, renderResults } from "./portal-results.js";
import { createLiveGrid } from "./portal-live-grid.js";
import { forecastSlide, heroCanvas, modelSlide } from "./portal-model.js";
import {
  conclusionSlide, extensionsSlide, landscapeSlide, leadSlide, loopSlide, pipelineSlide, scalingSlide, sigmaSlide,
  testsetSlide, tradeoffSlide,
} from "./portal-showcase.js";

const content = document.querySelector("#content");
const header = document.querySelector("#header");
const footer = document.querySelector("#footer");
const showcase = location.pathname === "/showcase";
document.body.classList.toggle("showcase", showcase);

const repo = "https://github.com/A1motoro/gabey";
const statuses = {
  available: ["Ready to run", "available"], planned: ["Planned", "planned"],
};
const slides = [
  { key: "question", chapter: "Problem", title: "Can prediction buy braking time?", subtitle: "Automatic emergency braking when a car cuts in" },
  { key: "landscape", chapter: "Baseline", custom: landscapeSlide, title: "252 cut-ins: where does prediction change the outcome?",
    subtitle: "Reactive braking against a constant-velocity (CV) forecast on the full synthetic grid." },
  { key: "trade-off", chapter: "Baseline", custom: tradeoffSlide, title: "Earlier braking: fewer collisions, more false alarms",
    subtitle: "Full threshold sweep and the collision boundary of every baseline system." },
  { key: "lead-time", chapter: "Baseline", custom: leadSlide, title: "CV buys time on synthetic roads, not on real ones",
    subtitle: "How much earlier CV brakes, and how fast its forecast drifts on recorded Waymo cut-ins." },
  { key: "data", chapter: "Neural network", custom: pipelineSlide, title: "One million windows of real traffic",
    subtitle: "How the Waymo Open Motion Dataset becomes a training set." },
  { key: "model", chapter: "Neural network", custom: modelSlide, title: "What did the network learn from real traffic?",
    subtitle: "A physics-anchored residual network that predicts a path and its uncertainty." },
  { key: "scaling", chapter: "Neural network", custom: scalingSlide, title: "More data, better forecasts",
    subtitle: "Validation error of four nested training sets, three seeds each." },
  { key: "forecast", chapter: "Neural network", custom: forecastSlide, title: "Watch the trained model forecast a cut-in",
    subtitle: "Every 0.1 s each model sees one second of history and predicts the next three." },
  { key: "sigma", chapter: "Neural network", custom: sigmaSlide, title: "From σ to a bigger braking footprint",
    subtitle: "How the uncertainty-aware assessor (NN-UA) turns predicted σ into earlier braking." },
  { key: "closed-loop", chapter: "Closed loop", custom: loopSlide, title: "Three cars, one cut-in, live",
    subtitle: "Reactive, CV and the trained network each drive the same scene in closed loop." },
  { key: "test-sets", chapter: "Closed loop", custom: testsetSlide, title: "Does the better forecaster brake better?",
    subtitle: "Closed-loop results on the boundary and primary test suites for every training size." },
  { key: "extensions", chapter: "Extensions", custom: extensionsSlide, title: "Beyond perfect tracks and a single car",
    subtitle: "LiDAR perception through occlusion, and the vehicle behind the ego." },
  { key: "conclusion", chapter: "Wrap-up", custom: conclusionSlide, title: "What we learned",
    subtitle: "Results, limits and next steps." },
];
const highlights = [
  ["exp06", "Synthetic Cut-in", "Frame-by-frame comparison"],
  ["exp02", "Trade-off Curves", "Collisions and false braking"],
  ["exp07", "Waymo Cases", "Recorded road data"],
];

function link(href, text, className = "") {
  return element("a", { href, text, className });
}

function button(text, click, className = "") {
  const node = element("button", { type: "button", text, className });
  node.addEventListener("click", click);
  return node;
}

function badge(text, variant = "") {
  return element("span", { className: `badge ${variant}`, text });
}

function setHeader() {
  const brand = element("a", { href: "/experiments", className: "brand", "aria-label": "gabey Experiment Catalog" }, [
    element("span", { className: "project-mark", text: "g", "aria-hidden": "true" }),
    element("span", { text: "gabey" }),
    element("span", { className: "project-slash", text: "/" }),
    element("strong", { text: showcase ? "Presentation" : "Experiment Hub" }),
  ]);
  const actions = element("div", { className: "header-actions" }, showcase ? [
    link("/experiments", "Experiment Catalog", "button"),
    button("Full Screen", async (event) => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.documentElement.requestFullscreen();
      } catch {
        event.currentTarget.textContent = t("Use browser full screen");
      }
    }, "primary fullscreen"),
  ] : [link("/showcase", "Presentation", "button primary")]);
  const languagePicker = element("div", { className: "language-picker", role: "group", "aria-label": "Language" });
  for (const [code, display] of [["en", "EN"], ["zh-CN", "中文"]]) {
    const toggle = button(display, () => switchLanguage(code));
    toggle.setAttribute("lang", code);
    toggle.setAttribute("aria-pressed", String(code === language));
    languagePicker.append(toggle);
  }
  actions.prepend(languagePicker);
  header.replaceChildren(element("div", { className: "header-inner" }, [brand, actions]));
  if (!showcase) footer.replaceChildren(element("span", { text: "AIE1903 · Predictive Braking Simulator" }),
    link(repo, "GitHub Repository"), link("/presentation", "Original 2.5D Demo"));
}

function makeHeader() {
  return element("section", { className: "overview" }, [
    element("div", { className: "project-title" }, [
      element("div", { className: "hero-mark", "aria-hidden": "true", text: "g" }),
      element("div", {}, [
        element("p", { className: "eyebrow", text: "AIE1903 · Autonomous Driving · Topic 9" }),
        element("h1", { text: "Predictive Braking Simulator" }),
      ]),
    ]),
    element("p", { className: "project-description", text: "Compare how prediction and braking strategies handle cut-ins, sudden braking, crossing vehicles, and approaching followers." }),
    element("div", { className: "highlights", "aria-label": "Featured Experiments" },
      highlights.map(([id, title, note]) => element("a", { href: `#${id}`, className: "highlight" }, [
        element("strong", { text: title }), element("span", { text: note }),
      ]))),
  ]);
}

function catalogIndex(experiments) {
  const filter = element("input", { type: "search", id: "experiment-search", placeholder: "Search by experiment, method, or ID",
    "aria-label": "Search by experiment, method, or ID", autocomplete: "off" });
  const groups = [...new Set(experiments.map((experiment) => experiment.group))];
  const list = element("div", { className: "directory-list" });
  const count = element("span", { className: "muted", role: "status" });
  const nav = element("nav", { className: "side-nav", "aria-label": "Experiment Groups" });
  let groupName = "";
  const tabs = [["", "All Experiments"], ...groups.map((name) => [name, name])].map(([key, display]) => {
    const tab = button(display, () => { groupName = key; render(); });
    nav.append(tab);
    return [key, tab];
  });
  const aside = element("aside", { className: "catalog-aside" }, [
    element("h2", { text: "Browse" }), nav,
    element("div", { className: "aside-links" }, [
      link("/showcase", "Presentation"), link("/presentation", "2.5D Cut-in Demo"), link(repo, "Source Code"),
    ]),
  ]);
  function render() {
    const query = filter.value.trim().toLowerCase();
    const visible = experiments.filter((experiment) =>
      (!groupName || experiment.group === groupName) &&
      `${experiment.id} ${experiment.title} ${experiment.description} ${experiment.searchText} ${experiment.command || ""}`.toLowerCase().includes(query));
    for (const [key, tab] of tabs) tab.setAttribute("aria-pressed", String(key === groupName));
    count.textContent = t("{count} experiments", { count: visible.length });
    const sections = groups.map((group) => {
      const rows = visible.filter((experiment) => experiment.group === group);
      if (!rows.length) return null;
      return element("section", { className: "panel directory-section" }, [
        element("h3", { text: group }), ...rows.map(experimentRow),
      ]);
    }).filter(Boolean);
    list.replaceChildren(...sections);
    if (!visible.length) list.replaceChildren(element("p", { className: "empty panel", text: "No matching experiments." }));
  }
  filter.addEventListener("input", render);
  render();
  return element("div", { className: "catalog-layout" }, [aside, element("section", { className: "directory" }, [
    element("div", { className: "directory-heading" }, [element("h2", { text: "Experiment Catalog" }), count, filter]),
    list,
  ])]);
}

function experimentRow(experiment) {
  return element("a", { className: "experiment-row", href: `#${experiment.id}` }, [
    element("span", { className: "row-id", text: experiment.id }),
    element("div", {}, [element("strong", { text: experiment.title }), element("p", { text: experiment.description })]),
    badge(...statuses[experiment.availability]),
  ]);
}

const statusLabels = {
  idle: ["Waiting to start", "planned"], queued: ["Queued", "planned"], running: ["Running live", "running"],
  ready: ["Live Results", "available"], fallback: ["Fallback results", "branch"], error: ["Run failed", "error"],
  planned: statuses.planned,
};
const sourceLabels = {
  live: "Generated by the current run.", cache: "From the latest successful local run.",
  snapshot: "From the bundled offline snapshot.", repository: "From existing repository artifacts.",
};

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(t("The local server returned HTTP {status}.", { status: response.status }));
  return response.json();
}

function experimentBody(experiment, { focused = false } = {}) {
  const wrapper = element("div", { className: "experiment-body" });
  const available = experiment.availability === "available";
  const line = element("div", { className: "run-status", role: "status", "aria-live": "polite" });
  const slot = element("div", { className: "result-slot", "aria-busy": String(available) });
  const hasGrid = focused && experiment.id === "exp06";
  const gridSlot = hasGrid ? element("div", { className: "grid-slot" }) : null;
  let grid;
  let gridView = hasGrid;
  const run = button("Run Again", () => load(true));
  const preview = button("View Offline Snapshot", toggleSnapshot);
  preview.hidden = true;
  const command = experiment.command
    ? element("details", { className: "command" }, [
      element("summary", { text: "Reproduction Command" }), element("code", { text: experiment.command }),
    ]) : null;
  const docs = link(experiment.report, "Experiment Notes", "button");
  const actions = element("div", { className: "run-actions" }, available ? [preview, run] : []);
  if (!focused) {
    actions.append(docs);
    if (experiment.id === "exp06") actions.append(link("/presentation", "Open 2.5D Demo", "button"));
  }
  wrapper.append(element("div", { className: "run-bar panel" }, [line, actions]));
  const gridButton = hasGrid ? button("Live Grid", () => switchView(true)) : null;
  const replayButton = hasGrid ? button("Road Replay", () => switchView(false)) : null;
  if (hasGrid) {
    wrapper.append(element("div", { className: "slide-view-switch" }, [gridButton, replayButton]), gridSlot);
    resetGrid();
    switchView(true);
  }
  wrapper.append(slot);
  if (command && !focused) wrapper.append(command);

  function switchView(showGrid) {
    gridView = showGrid;
    gridSlot.hidden = !showGrid;
    slot.hidden = showGrid;
    gridButton.setAttribute("aria-pressed", String(showGrid));
    replayButton.setAttribute("aria-pressed", String(!showGrid));
  }

  function resetGrid() {
    grid = createLiveGrid();
    gridSlot.replaceChildren(grid.root);
    replayButton.disabled = true;
  }

  let attempt = 0;
  let viewingSnapshot = false;
  let currentStatus;
  const path = `/api/portal/${experiment.id}`;
  const pending = (status) => ["idle", "queued", "running"].includes(status.status);

  function show(status) {
    currentStatus = status;
    const [statusText, variant] = statusLabels[status.status];
    const text = viewingSnapshot && status.status === "ready" ? "Live run ready" : statusText;
    line.replaceChildren(badge(text, variant), element("span", {
      text: [
        status.timeout_seconds == null ? t(status.message)
          : t("Run exceeded {seconds} seconds.", { seconds: status.timeout_seconds }),
        t(viewingSnapshot ? "Viewing the offline snapshot." : sourceLabels[status.source]),
      ]
        .filter(Boolean).join(" "),
    }));
    if (hasGrid) {
      gridButton.textContent = t(viewingSnapshot || status.status === "fallback" ? "Case Grid" : "Live Grid");
      if (!viewingSnapshot && status.progress) grid.update(status.progress, { live: true });
    }
    if (available) {
      run.disabled = pending(status);
      preview.hidden = viewingSnapshot ? pending(status) || !status.files?.length : !pending(status);
      preview.textContent = t(viewingSnapshot
        ? status.source === "live" ? "View Live Results" : "View Fallback Results"
        : "View Offline Snapshot");
    }
  }

  async function display(status, seq, { replaceGrid = false } = {}) {
    const snapshot = viewingSnapshot;
    const [result, data] = await Promise.all([
      renderResults(experiment, status, { focused }),
      hasGrid ? readLiveGrid(status) : null,
    ]);
    if (!wrapper.isConnected || seq !== attempt || viewingSnapshot !== snapshot) return;
    slot.replaceChildren(result);
    if (!hasGrid) return;
    if (replaceGrid) resetGrid();
    replayButton.disabled = false;
    if (data.slots) {
      grid.update(data);
      gridButton.disabled = false;
    } else {
      gridButton.disabled = true;
      switchView(false);
    }
  }

  async function toggleSnapshot() {
    const seq = attempt;
    const target = viewingSnapshot ? currentStatus : await api(`${path}/snapshot`).catch(() => null);
    if (!target?.files.length || !wrapper.isConnected || seq !== attempt) return;
    const next = !viewingSnapshot;
    viewingSnapshot = next;
    show(currentStatus);
    try {
      await display(target, seq, { replaceGrid: true });
    } catch {
      if (seq !== attempt) return;
      viewingSnapshot = !next;
      show(currentStatus);
    }
  }

  async function load(force = false) {
    if (!available) {
      show({ status: experiment.availability });
      slot.replaceChildren(element("p", { className: "empty panel", text: "The perception delay experiment is planned. Results will appear here once it is implemented." }));
      return;
    }
    const seq = ++attempt;
    viewingSnapshot = false;
    if (hasGrid) {
      resetGrid();
      gridButton.disabled = false;
      if (!gridView) switchView(true);
    }
    slot.setAttribute("aria-busy", "true");
    show({ status: "idle" });
    const slow = ["exp02", "exp03", "exp05", "exp09"].includes(experiment.id);
    slot.replaceChildren(element("p", { className: "empty panel", text: slow
      ? "Starting the quick batch run. You can browse other experiments while it runs."
      : "Starting the experiment. Charts and case replays will appear when the run finishes." }));
    try {
      let status = await api(path);
      if (force || status.status === "idle") {
        status = await api(path, { method: "POST", headers: { "X-PBS-Portal": "1" } });
      }
      while (wrapper.isConnected && seq === attempt && ["queued", "running"].includes(status.status)) {
        show(status);
        await new Promise((resolve) => setTimeout(resolve, hasGrid ? 200 : 1250));
        if (!wrapper.isConnected || seq !== attempt) return;
        status = await api(path);
      }
      if (!wrapper.isConnected || seq !== attempt) return;
      if (!viewingSnapshot && status.files.length) {
        await display(status, seq, { replaceGrid: status.source !== "live" });
      } else if (!viewingSnapshot) {
        if (hasGrid) {
          gridButton.disabled = true;
          switchView(false);
        }
        slot.replaceChildren(element("p", { className: "empty panel", text: "No results are available for this run." }));
      }
      show(status);
    } catch (error) {
      if (!wrapper.isConnected || seq !== attempt) return;
      show({ status: "error", message: error.message });
      if (hasGrid) switchView(false);
      slot.replaceChildren(element("p", { className: "empty panel", text: "Results could not be loaded. Run the experiment again or open the experiment notes." }));
    } finally {
      if (seq === attempt) slot.setAttribute("aria-busy", "false");
    }
  }
  queueMicrotask(() => { if (wrapper.isConnected) load(); });
  return wrapper;
}

function detail(experiment) {
  return element("article", { className: "detail" }, [
    element("nav", { className: "breadcrumbs", "aria-label": "Breadcrumbs" }, [
      link("/experiments", "All Experiments"), element("span", { text: "/" }),
      element("span", { text: experiment.id, "aria-current": "page" }),
    ]),
    element("header", { className: "detail-header" }, [
      badge(experiment.group), element("h1", { text: experiment.title }),
      element("p", { className: "muted", text: experiment.description }),
    ]),
    experimentBody(experiment),
  ]);
}

function intro() {
  return element("section", { className: "intro" }, [
    element("div", { className: "intro-hero" }, [
      element("p", { className: "intro-question", text: "Prediction can help the system brake early enough to avoid a collision. It can also trigger unnecessary braking. How do we measure both outcomes?" }),
      heroCanvas(),
    ]),
    element("div", { className: "mechanisms" }, [
      ["reactive", "Reactive", "Estimates time to collision from the current longitudinal gap and relative speed of vehicles already in the ego lane."],
      ["cv", "Predictive", "Forecasts nearby vehicles' motion in two dimensions and checks whether a cut-in will cross the ego vehicle's path."],
      ["nn_waymo", "Trained NN", "A residual network trained on one million Waymo windows corrects the constant-velocity forecast and reports its uncertainty."],
      ["oracle", "Oracle", "Uses the simulated future trajectory to benchmark how many collisions could be avoided with perfect foresight."],
    ].map(([key, name, text]) => element("article", { className: "panel mechanism", "data-system": key }, [
      element("h3", { text: name }), element("p", { text }),
    ]))),
    element("p", { className: "muted", text: "Each scenario is also run without braking. Collisions and false braking are counted separately." }),
  ]);
}

function slideIndex() {
  const hash = location.hash.slice(1);
  const direct = slides.findIndex((slide) => slide.key === hash);
  if (direct >= 0) return direct;
  const legacy = ["question", "cut-in", "trade-off", "waymo", "rear-end"][Number(hash) - 1];
  const experiment = new URLSearchParams(location.search).get("experiment");
  const priorTab = { "trade-off": ["exp03", "exp05"], waymo: ["exp08"] }[legacy];
  if (priorTab?.includes(experiment)) return slides.findIndex(({ id }) => id === experiment);
  return Math.max(0, slides.findIndex(({ key }) => key === legacy));
}

function slideHref(index) {
  const url = new URL(location.href);
  url.searchParams.delete("experiment");
  url.hash = slides[index].key;
  return url.pathname + url.search + url.hash;
}

function goToSlide(index) {
  location.assign(slideHref(index));
}

function toggleFullScreen(event) {
  const target = event?.currentTarget;
  (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen())
    ?.catch?.(() => { if (target) target.textContent = t("Use browser full screen"); });
}

function showSlide(experiments) {
  const index = slideIndex();
  const slide = slides[index];
  const experiment = experiments.find(({ id }) => id === slide.id);
  const stage = element("div", { className: "stage-content" }, [
    slide.custom ? slide.custom() : experiment ? experimentBody(experiment, { focused: true }) : intro(),
  ]);
  const jump = element("select", { "aria-label": "Jump to slide" }, slides.map(({ title }, slideNumber) =>
    element("option", { value: slideNumber, text: (slideNumber + 1) + ". " + t(title) })));
  jump.value = index;
  jump.addEventListener("change", () => goToSlide(Number(jump.value)));
  const previous = index > 0 ? link(slideHref(index - 1), "← Previous", "button") : element("span", { className: "button-placeholder" });
  const next = index < slides.length - 1
    ? link(slideHref(index + 1), "Next →", "button primary")
    : link("/experiments", "Back to Experiments", "button primary");
  const progress = element("div", { className: "deck-progress", "aria-hidden": "true" },
    slides.map((_, i) => element("a", { href: slideHref(i), className: i === index ? "current" : i < index ? "done" : "", tabindex: "-1" })));
  const languages = element("div", { className: "language-picker", role: "group", "aria-label": "Language" });
  for (const [code, display] of [["en", "EN"], ["zh-CN", "中文"]]) {
    const toggle = button(display, () => switchLanguage(code));
    toggle.setAttribute("lang", code);
    toggle.setAttribute("aria-pressed", String(code === language));
    languages.append(toggle);
  }
  const counter = String(index + 1).padStart(2, "0") + " / " + String(slides.length).padStart(2, "0");
  return element("div", { className: "slide-shell" }, [
    element("article", { className: "stage", "aria-label": "Presentation slide", "data-slide": slide.key }, [
      element("header", { className: "stage-header" }, [
        element("p", { className: "stage-eyebrow" }, [counter, element("span", { text: slide.chapter || "" })]),
        element("h1", { text: slide.title }), element("p", { text: slide.subtitle }),
      ]),
      stage,
    ]),
    element("nav", { className: "chapter-controls", "aria-label": "Chapter Navigation" }, [
      previous, jump, progress,
      element("span", { className: "muted nav-hint", text: "← / → · F full screen" }),
      languages,
      link("/experiments", "Catalog", "button quiet"),
      button("Full Screen", toggleFullScreen, "fullscreen quiet"),
      next,
    ]),
  ]);
}

function route(experiments) {
  const experiment = experiments.find((entry) => `#${entry.id}` === location.hash);
  const title = showcase ? slides[slideIndex()].title : experiment?.title || "Experiment Hub";
  document.title = `${t(title)} · gabey`;
  if (showcase) content.replaceChildren(showSlide(experiments));
  else if (experiment) content.replaceChildren(detail(experiment));
  else content.replaceChildren(makeHeader(), catalogIndex(experiments));
  window.scrollTo(0, 0);
}

if (showcase) {
  document.addEventListener("fullscreenchange", () => {
    for (const toggle of document.querySelectorAll(".fullscreen")) {
      toggle.textContent = t(document.fullscreenElement ? "Exit Full Screen" : "Full Screen");
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
        event.target.closest?.("input,select,textarea,[contenteditable]")) return;
    if (event.key.toLowerCase() === "f") { event.preventDefault(); toggleFullScreen(); return; }
    const forward = ["ArrowRight", "PageDown"].includes(event.key), backward = ["ArrowLeft", "PageUp"].includes(event.key);
    const direction = forward ? 1 : backward ? -1 : 0;
    const next = event.key === "Home" ? 0 : event.key === "End" ? slides.length - 1 : slideIndex() + direction;
    if ((direction || ["Home", "End"].includes(event.key)) && next >= 0 && next < slides.length && next !== slideIndex()) {
      event.preventDefault();
      goToSlide(next);
    }
  });
}

document.querySelector(".skip").textContent = t("Skip to content");
document.querySelector(".loading").textContent = t("Loading experiments…");
setHeader();
try {
  const experiments = (await api("/api/portal")).map((experiment) => ({
    ...experiment, title: t(experiment.title), description: t(experiment.description), group: t(experiment.group),
    searchText: [experiment.title, experiment.description].join(" "),
  }));
  if (showcase) {
    const canonical = slideHref(slideIndex());
    if (canonical !== location.pathname + location.search + location.hash) history.replaceState(null, "", canonical);
  }
  route(experiments);
  window.addEventListener("hashchange", () => {
    if (location.hash !== "#content") {
      route(experiments);
      content.focus({ preventScroll: true });
    }
  });
} catch (error) {
  content.replaceChildren(element("p", { className: "empty panel", text: t("Could not load the experiment catalog. {message}", { message: error.message }) }));
}
