import { t } from "./portal-i18n.js";
import { element } from "./portal-charts.js";

export const btn = (text, onClick) => {
  const node = element("button", { type: "button", text });
  node.addEventListener("click", onClick);
  return node;
};

export function playback(times, draw, { smooth = false, scrubbable = true } = {}) {
  const samples = times.map(Number);
  const last = samples.length - 1;
  const controls = element("div", { className: "playback-controls" });
  const timeline = scrubbable
    ? element("input", { type: "range", min: "0", max: String(last), value: "0", "aria-label": "Replay timeline" })
    : element("progress", { className: "replay-progress", max: samples[last], value: "0",
      "aria-label": "Replay progress" });
  const timer = element("output", { className: "timecode" });
  let tick = null;
  let index = 0;
  let position = samples[0];
  const play = btn("Play", () => {
    if (tick !== null) {
      stop();
      return;
    }
    if (index === last) seek(0);
    play.textContent = t("Pause");
    const started = performance.now() - 1000 * position;
    const update = (now) => {
      if (!controls.isConnected) { stop(); return; }
      position = Math.min(samples[last], (now - started) / 1000);
      const previous = index;
      while (index < last && samples[index + 1] <= position) index++;
      if (smooth || index !== previous) render();
      if (index === last) stop();
      else tick = requestAnimationFrame(update);
    };
    tick = requestAnimationFrame(update);
  });
  function stop() {
    if (tick !== null) cancelAnimationFrame(tick);
    tick = null;
    play.textContent = t("Play");
  }
  function render() {
    const next = samples[index + 1];
    const fraction = smooth && next != null ? (position - samples[index]) / (next - samples[index]) : 0;
    timeline.value = scrubbable ? index : position;
    const digits = (smooth ? position : samples[index]).toFixed(1);
    const timecode = digits + " / " + samples[last].toFixed(1) + " s";
    if (timecode !== timer.textContent) timer.textContent = timecode;
    draw(index, fraction, position);
  }
  function seek(frame) {
    index = Math.max(0, Math.min(frame, last));
    position = samples[index];
    render();
  }
  function seekTime(time) {
    stop();
    position = Math.max(samples[0], Math.min(time, samples[last]));
    index = samples.findLastIndex((sample) => sample <= position);
    render();
  }
  if (scrubbable) {
    timeline.addEventListener("input", () => { stop(); seek(Number(timeline.value)); });
  }
  controls.append(play, btn("Restart", () => { stop(); seek(0); }), timeline, timer);
  seek(0);
  return { controls, seek: (frame) => { stop(); seek(frame); }, seekTime };
}
