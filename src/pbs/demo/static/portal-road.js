/* Top-down road art shared by the showcase canvases: asphalt, lane markings, cars with
   brake lights, forecast paths that fade with look-ahead, and uncertainty ellipses.
   Coordinates are world metres; view() maps them to canvas pixels (+y is up). */
export function view(w, h, cx, cy, s) {
  return {w, h, cx, cy, s, p: (x, y) => [w / 2 + (x - cx) * s, h / 2 - (y - cy) * s]};
}
export function polyline(c, v, poly) {
  c.beginPath();
  poly.forEach(([x, y], i) => { const [px, py] = v.p(x, y); i ? c.lineTo(px, py) : c.moveTo(px, py); });
}
export function road(c, v, opts) {
  const {lines, lane, mapped, egoPath} = opts;
  const bg = c.createLinearGradient(0, 0, 0, v.h);
  bg.addColorStop(0, '#0e1418'); bg.addColorStop(1, '#0b1013');
  c.fillStyle = bg; c.fillRect(0, 0, v.w, v.h);
  // Ground texture: faint grid moving with the world so motion reads at a glance.
  const step = 10 * v.s, ox = ((-v.cx * v.s) % step + step) % step;
  c.strokeStyle = 'rgba(255,255,255,.025)'; c.lineWidth = 1;
  for (let x = v.w / 2 + ox - Math.ceil(v.w / step) * step; x < v.w; x += step) { c.beginPath(); c.moveTo(x, 0); c.lineTo(x, v.h); c.stroke(); }
  const markW = Math.max(1.3, .14 * v.s);
  if (mapped) {
    c.lineCap = 'round';
    for (const poly of lines) { polyline(c, v, poly); c.strokeStyle = 'rgba(214,222,210,.55)'; c.lineWidth = markW; c.stroke(); }
  } else {
    const ys = lines.map(l => l[0][1]), top = Math.max(...ys), bottom = Math.min(...ys);
    const [, yt] = v.p(0, top), [, yb] = v.p(0, bottom);
    const g = c.createLinearGradient(0, yt, 0, yb);
    g.addColorStop(0, '#222a31'); g.addColorStop(.5, '#1d252b'); g.addColorStop(1, '#222a31');
    c.fillStyle = g; c.fillRect(0, yt, v.w, yb - yt);
    c.fillStyle = 'rgba(255,255,255,.035)'; c.fillRect(0, yt - .35 * v.s, v.w, .35 * v.s); c.fillRect(0, yb, v.w, .35 * v.s);
    lines.forEach((poly, i) => {
      const outer = i === 0 || i === lines.length - 1;
      polyline(c, v, poly);
      c.strokeStyle = outer ? 'rgba(222,228,214,.85)' : 'rgba(222,228,214,.7)';
      c.lineWidth = markW;
      // Anchor the 3 m dash / 6 m gap pattern to world x so dashes stream backwards past a
      // moving camera instead of travelling with it.
      if (!outer) { c.setLineDash([3 * v.s, 6 * v.s]); c.lineDashOffset = (((poly[0][0] % 9) + 9) % 9) * v.s; }
      c.stroke(); c.setLineDash([]); c.lineDashOffset = 0;
    });
  }
  if (egoPath) {
    polyline(c, v, egoPath); c.strokeStyle = 'rgba(120,200,255,.13)'; c.lineWidth = Math.max(2, lane * .5 * v.s); c.stroke();
  }
}
export function rounded(c, x, y, w, h, r) { c.beginPath(); c.roundRect(x, y, w, h, r); }
export function shade(hex, f) {
  const n = parseInt(hex.slice(1), 16), ch = [n >> 16, n >> 8 & 255, n & 255];
  return '#' + ch.map(v => Math.max(0, Math.min(255, Math.round(f < 0 ? v * (1 + f) : v + (255 - v) * f))).toString(16).padStart(2, '0')).join('');
}
/** Top-down car. brake: 'off' | 'soft' | 'hard'. */
export function car(c, v, x, y, heading, o) {
  const [px, py] = v.p(x, y), L = (o.length || 4.8) * v.s, W = (o.width || 2.0) * v.s, body = o.color || '#8794a0';
  c.save(); c.translate(px, py); c.rotate(-heading);
  if (o.halo) { c.shadowColor = o.halo; c.shadowBlur = 18; }
  else { c.shadowColor = 'rgba(0,0,0,.55)'; c.shadowBlur = 10; c.shadowOffsetY = 3; }
  const g = c.createLinearGradient(0, -W / 2, 0, W / 2);
  g.addColorStop(0, shade(body, -.25)); g.addColorStop(.5, shade(body, .12)); g.addColorStop(1, shade(body, -.25));
  rounded(c, -L / 2, -W / 2, L, W, Math.min(W * .35, 6)); c.fillStyle = g; c.fill();
  c.shadowColor = 'transparent'; c.shadowBlur = 0; c.shadowOffsetY = 0;
  // Glass: windscreen, roof, rear window.
  c.fillStyle = 'rgba(8,14,20,.82)';
  rounded(c, L * .1, -W * .36, L * .17, W * .72, 2); c.fill();
  rounded(c, -L * .34, -W * .32, L * .12, W * .64, 2); c.fill();
  c.fillStyle = shade(body, .05); rounded(c, -L * .2, -W * .34, L * .28, W * .68, 2); c.fill();
  // Lights.
  const hl = Math.max(1.5, W * .14);
  c.fillStyle = '#fff6d6';
  c.fillRect(L / 2 - hl * .6, -W * .42, hl * .6, W * .2); c.fillRect(L / 2 - hl * .6, W * .22, hl * .6, W * .2);
  const on = o.brake && o.brake !== 'off';
  if (on) { c.shadowColor = o.brake === 'hard' ? '#ff2b2b' : '#ff7a3a'; c.shadowBlur = o.brake === 'hard' ? 22 : 12; }
  c.fillStyle = on ? (o.brake === 'hard' ? '#ff3b3b' : '#ff8a4a') : '#6e2a2a';
  c.fillRect(-L / 2, -W * .44, hl * .7, W * .24); c.fillRect(-L / 2, W * .2, hl * .7, W * .24);
  c.restore();
  if (o.label) {
    c.font = `600 ${Math.max(10, Math.min(13, v.s * .9))}px Inter, "Avenir Next", system-ui, sans-serif`;
    const tw = c.measureText(o.label).width + 10, th = 17, ly = py - W / 2 - th - 6;
    c.fillStyle = 'rgba(11,16,20,.86)'; rounded(c, px - tw / 2, ly, tw, th, 4); c.fill();
    c.fillStyle = o.labelColor || '#e9eef2'; c.textAlign = 'center'; c.textBaseline = 'middle';
    c.fillText(o.label, px, ly + th / 2 + .5); c.textBaseline = 'alphabetic';
  }
}
/** Forecast polyline that fades with look-ahead; dots mark every second. */
export function forecast(c, v, start, points, color, o = {}) {
  const all = [start, ...points];
  c.lineCap = 'round'; c.lineJoin = 'round';
  c.setLineDash(o.dash || []);
  for (let i = 1; i < all.length; i++) {
    const a = v.p(...all[i - 1]), b = v.p(...all[i]);
    c.globalAlpha = (o.alpha ?? 1) * (1 - .55 * i / all.length);
    c.beginPath(); c.moveTo(...a); c.lineTo(...b); c.strokeStyle = color; c.lineWidth = o.width || 3; c.stroke();
  }
  c.setLineDash([]);
  c.globalAlpha = o.alpha ?? 1;
  const per = o.dotsEvery || 10;
  for (let i = per - 1; i < points.length; i += per) {
    const [px, py] = v.p(...points[i]);
    c.beginPath(); c.arc(px, py, o.dot || 4, 0, Math.PI * 2); c.fillStyle = color; c.fill();
    c.lineWidth = 2; c.strokeStyle = '#0b1014'; c.stroke();
  }
  c.globalAlpha = 1;
}
export function sigma(c, v, point, std, heading, color) {
  const [px, py] = v.p(...point);
  c.beginPath(); c.ellipse(px, py, Math.max(1, std[0] * v.s), Math.max(1, std[1] * v.s), -heading, 0, Math.PI * 2);
  c.globalAlpha = .16; c.fillStyle = color; c.fill();
  c.globalAlpha = .55; c.lineWidth = 1.2; c.strokeStyle = color; c.stroke(); c.globalAlpha = 1;
}
export function footprint(c, v, point, heading, length, width, color) {
  const [px, py] = v.p(...point);
  c.save(); c.translate(px, py); c.rotate(-heading);
  c.setLineDash([5, 4]); c.lineWidth = 1.6; c.strokeStyle = color;
  c.strokeRect(-length * v.s / 2, -width * v.s / 2, length * v.s, width * v.s);
  c.restore();
}
export function burst(c, v, x, y) {
  const [px, py] = v.p(x, y);
  for (const [r, a] of [[26, .18], [16, .35]]) { c.beginPath(); c.arc(px, py, r, 0, Math.PI * 2); c.fillStyle = `rgba(235,98,99,${a})`; c.fill(); }
  c.beginPath(); c.arc(px, py, 26, 0, Math.PI * 2); c.strokeStyle = '#eb6263'; c.lineWidth = 2; c.stroke();
}
export function scaleBar(c, v) {
  const len = v.s * 10 > v.w / 4 ? 5 : 10, px = len * v.s;
  c.fillStyle = 'rgba(233,238,242,.7)'; c.fillRect(v.w - px - 16, 26, px, 2);
  c.fillRect(v.w - px - 16, 22, 1.5, 6); c.fillRect(v.w - 17.5, 22, 1.5, 6);
  c.font = '11px Inter, system-ui, sans-serif'; c.textAlign = 'right'; c.fillText(len + ' m', v.w - 16, 18);
}
export function context(canvas) {
  const r = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const c = canvas.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, r.width, r.height);
  return [c, r.width, r.height];
}
