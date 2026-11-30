(() => {
'use strict';
// Two-parameter toy used by every figure. All statistics are exact (enumeration over fork outcomes).
const Toy = (() => {
  const K = 3, p = 0.8, q = 0.5;
  const J = Math.pow(p, K);
  const G1 = K * J * (1 - p);
  const forkPos = L => [1, 2, 3].map(k => Math.round(L * k / 3 - L / 12)); // 1-based token index
  // steps at the forks for a given outcome (array of booleans)
  function deltas(right) {
    const d = []; let alive = true;
    for (let k = 0; k < K; k++) {
      if (!alive) { d.push(0); continue; }
      const vb = Math.pow(p, K - k), va = right[k] ? Math.pow(p, K - k - 1) : 0;
      d.push(va - vb); if (!right[k]) alive = false;
    }
    return d;
  }
  const xFork = r => (r ? 1 : 0) - p;
  // mask weight m(t,u): how much of step u is charged to token t
  const masks = {
    outcome: () => 1,
    baseline: (t, u) => (u >= t ? 1 : 0),
    gae: lam => (t, u) => (u > t ? Math.pow(lam, u - t) : u === t ? 1 : 0),
    local: (t, u) => (u === t ? 1 : 0),
  };
  // exact mean and variance of one response's estimate under a mask, with the exact value
  function stats(L, m) {
    const fp = forkPos(L);
    let mu1 = 0, m2 = 0, v2 = 0;
    for (let o = 0; o < 1 << K; o++) {
      const right = [0, 1, 2].map(k => !!(o >> k & 1));
      let pr = 1; right.forEach(r => pr *= r ? p : 1 - p);
      const d = deltas(right);
      let s1 = 0, sw2 = 0;
      for (let t = 1; t <= L; t++) {
        let w = 0; for (let k = 0; k < K; k++) w += m(t, fp[k]) * d[k];
        const fi = fp.indexOf(t);
        if (fi >= 0) s1 += w * xFork(right[fi]); else sw2 += w * w;
      }
      mu1 += pr * s1; m2 += pr * s1 * s1; v2 += pr * sw2 * q * (1 - q);
    }
    const var1 = m2 - mu1 * mu1, var2 = v2;
    return { mu1, b: 0, var1, var2, tr: var1 + var2, nu: (var1 + var2) / (G1 * G1) };
  }
  // Local credit with a learned critic Vhat(s) = V(s) + e * (number of A minus number of B so far) / 2.
  // Weights: Vhat(s_{t+1}) - Vhat(s_t) for t < L, and R - Vhat(s_L) at the last token (the true reward closes the sum).
  // A filler token before the end gets e * x_t, so each adds e * q(1-q) to theta_2: the bias.
  // The last token (a filler in every layout used) gets -e * (sum of earlier x_j): no bias, some variance.
  function critic(L, e) {
    const fp = forkPos(L), nf = L - K;
    if (fp.indexOf(L) >= 0) throw new Error('layout must end on a filler token');
    const base = stats(L, masks.local), x2m = q * (1 - q), x2v = q * Math.pow(1 - q, 4) + (1 - q) * Math.pow(q, 4) - x2m * x2m;
    const b = e * (nf - 1) * x2m;
    const var2 = e * e * ((nf - 1) * x2v + x2m * (nf - 1) * x2m);
    return { mu1: base.mu1, b, var1: base.var1, var2, tr: base.var1 + var2, nu: (base.var1 + var2) / (G1 * G1) };
  }
  return { K, p, q, J, G1, forkPos, deltas, xFork, masks, stats, critic };
})();

const P = {"seed2":221278,"go":{"w":[0.5,0.53,0.47,0.49,0.51],"tau":0.03,"snr1":0.000400160064025611,"nu":2498.9999999999955,"cosS":0.87,"ps":[0.091,0.673,0.012,0.047,0.177],"cps":[1,2,3,6,10,18,32,56,100,178,316,562,1000,1778,3162,5623,10000,17783,31623,56234,100000],"med":[0,0,0,0,0,0.102,0.158,0.204,0.264,0.311,0.396,0.495,0.599,0.719,0.811,0.886,0.932,0.96,0.978,0.987,0.993],"q25":[-0.25,-0.316,-0.267,-0.335,-0.335,-0.309,-0.273,-0.204,-0.167,-0.114,0,0.152,0.315,0.496,0.663,0.794,0.879,0.931,0.96,0.978,0.987],"q75":[0.25,0.408,0.401,0.417,0.442,0.486,0.531,0.548,0.6,0.635,0.683,0.739,0.804,0.864,0.906,0.941,0.965,0.98,0.989,0.993,0.996],"seed":2675,"nMatch":4985},"seed6":2528};
const LEN = {"L":[16,64,256,1024,4096],"r":[{"r":0,"B":[1417,6439,20063,95958,361254]},{"r":0.1,"B":[1534,5898,20108,53085,109289]},{"r":0.3,"B":[1355,4515,10170,13466,15226]},{"r":1,"B":[1340,1391,1408,1390,1410]}]};

// ---------- helpers ----------
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const ease = u => (u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2);
const seg = (u, a, b) => clamp((u - a) / (b - a), 0, 1);
function rng32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function pop(v) { v = v - ((v >>> 1) & 0x55555555); v = (v & 0x33333333) + ((v >>> 2) & 0x33333333); return (((v + (v >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24; }
let C = {};
// When the article is embedded in another site its colour tokens live on the wrapper, not on the root element.
const HOST = document.querySelector('[data-watn]') || document.documentElement;
function readColors() { const s = getComputedStyle(HOST); for (const k of ['paper', 'card', 'ink', 'body', 'muted', 'rule', 'soft', 'sig', 'noise', 'past']) C[k] = s.getPropertyValue('--' + k).trim(); }
readColors();
function hexA(hex, a) { const n = parseInt(hex.slice(1), 16); return 'rgba(' + (n >> 16 & 255) + ',' + (n >> 8 & 255) + ',' + (n & 255) + ',' + a + ')'; }
const FONT = '"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif';
function T(ctx, s, x, y, o) { o = o || {}; ctx.font = (o.w || 400) + ' ' + (o.size || 13) + 'px ' + FONT; ctx.fillStyle = o.color || C.muted; ctx.textAlign = o.align || 'left'; ctx.textBaseline = o.base || 'alphabetic'; ctx.fillText(s, x, y); }
function line(ctx, x1, y1, x2, y2, color, w, dash) { ctx.beginPath(); ctx.setLineDash(dash || []); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.strokeStyle = color; ctx.lineWidth = w || 1; ctx.stroke(); ctx.setLineDash([]); }
function arrow(ctx, x1, y1, x2, y2, color, w, dash) { line(ctx, x1, y1, x2, y2, color, w, dash); const a = Math.atan2(y2 - y1, x2 - x1), h = 4 + 2.2 * w; ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - h * Math.cos(a - 0.42), y2 - h * Math.sin(a - 0.42)); ctx.lineTo(x2 - h * Math.cos(a + 0.42), y2 - h * Math.sin(a + 0.42)); ctx.closePath(); ctx.fillStyle = color; ctx.fill(); }
function rr(ctx, x, y, w, h, r) { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h); }
const fnum = x => (x >= 1000 ? Math.round(x).toLocaleString('en-US') : x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2));
const sgn = (x, d) => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(d == null ? 2 : d);

// ---------- figure engine ----------
const figs = {};
function makeFig(root, def) {
  const stage = root.querySelector('.stage'), cv = stage.querySelector('canvas'), ctx = cv.getContext('2d');
  let W = def.W, H = def.H, narrow = false, ox = 0, oy = 0; cv.style.aspectRatio = W + ' / ' + H;
  const caps = Array.from(root.querySelectorAll('.caps > li'));
  const bPrev = root.querySelector('.prev'), bPlay = root.querySelector('.play'), bNext = root.querySelector('.next'), count = root.querySelector('.count');
  const labs = {}; stage.querySelectorAll('.lab').forEach(el => { labs[el.dataset.k] = el; });
  const outs = {}; root.querySelectorAll('output[data-o]').forEach(el => { outs[el.dataset.o] = el; });
  const sl = {}; root.querySelectorAll('input[data-p]').forEach(el => { sl[el.dataset.p] = el; });
  const st = def.init(); st.user = {};
  let step = 0, t = 0, running = false, auto = false, visible = false, started = false, scale = 1, dpr = 1, raf = 0, last = 0;
  const shown = new Set();
  const api = {
    lab(k, x, y) { const el = labs[k]; if (!el) return; shown.add(k); el.style.left = ((x + ox) * scale) + 'px'; el.style.top = ((y + oy) * scale) + 'px'; },
    blk(dx, dy) { ox = dx; oy = dy; ctx.setTransform(scale * dpr, 0, 0, scale * dpr, dx * scale * dpr, dy * scale * dpr); },
    lw(k) { const el = labs[k]; return el ? el.offsetWidth / scale : 0; },
  };
  function draw() {
    ox = 0; oy = 0; ctx.setTransform(scale * dpr, 0, 0, scale * dpr, 0, 0); ctx.clearRect(0, 0, W, H); shown.clear();
    const s = def.steps[step];
    def.draw(ctx, st, { step, u: clamp(t / s.dur, 0, 1), t, lab: api.lab, lw: api.lw, blk: api.blk, narrow, mouse });
    for (const k in labs) labs[k].style.visibility = shown.has(k) ? 'visible' : 'hidden';
    if (def.read) def.read(st, outs, step);
    for (const p in sl) if (document.activeElement !== sl[p]) sl[p].value = def.sl[p].get(st);
  }
  function resize() { const w = stage.clientWidth; if (!w) return; narrow = !!def.narrow && w < 560; W = narrow ? def.narrow.W : def.W; H = narrow ? def.narrow.H : def.H; cv.style.aspectRatio = W + ' / ' + H; scale = w / W; dpr = window.devicePixelRatio || 1; cv.width = Math.round(w * dpr); cv.height = Math.round(w * H / W * dpr); stage.style.setProperty('--s', scale.toFixed(3)); draw(); }
  function enter(i) {
    step = clamp(i, 0, def.steps.length - 1); t = 0; st.user = {}; const s = def.steps[step]; if (s.enter) s.enter(st);
    caps.forEach((li, j) => li.classList.toggle('on', j === step)); count.textContent = (step + 1) + ' / ' + def.steps.length;
    bPrev.disabled = step === 0; bNext.disabled = step === def.steps.length - 1;
  }
  function advance(dt) { const s = def.steps[step]; t += dt; const u = clamp(t / s.dur, 0, 1); if (s.anim) s.anim(st, u, t); if (def.tick) def.tick(st, dt, step, u, t); }
  function settle(sec) { const T0 = sec == null ? def.steps[step].dur : sec; for (let x = 0; x < T0; x += 1 / 30) advance(1 / 30); }
  function frame(now) {
    raf = 0; if (!running || !visible) return;
    const dt = Math.min(0.05, (now - last) / 1000); last = now; advance(dt);
    const s = def.steps[step];
    if (auto && t > s.dur + (s.hold == null ? 2 : s.hold)) { if (step < def.steps.length - 1) enter(step + 1); else auto = false; }
    draw(); raf = requestAnimationFrame(frame);
  }
  function kick() { if (reduce) { draw(); return; } if (running && visible && !raf) { last = performance.now(); raf = requestAnimationFrame(frame); } }
  function setRunning(r) { running = r; bPlay.classList.toggle('on', r); bPlay.setAttribute('aria-label', r ? 'Pause' : 'Play'); kick(); }
  function go(i) { auto = false; enter(i); if (reduce) { settle(); draw(); } else setRunning(true); }
  bPrev.addEventListener('click', () => go(step - 1));
  bNext.addEventListener('click', () => go(step + 1));
  bPlay.addEventListener('click', () => {
    if (reduce) { enter(step < def.steps.length - 1 ? step + 1 : 0); settle(); draw(); return; }
    if (running) { setRunning(false); return; }
    if (step === def.steps.length - 1 && t > def.steps[step].dur) enter(0);
    auto = true; setRunning(true);
  });
  for (const p in sl) sl[p].addEventListener('input', () => {
    st.user[p] = true; auto = false; def.sl[p].set(st, +sl[p].value); if (def.onParam) def.onParam(st, p);
    if (reduce || !running) { settle(2); draw(); }
  });
  let mouse = null;
  if (def.hover) {
    cv.addEventListener('pointermove', e => { const r = cv.getBoundingClientRect(); mouse = { x: (e.clientX - r.left) / scale, y: (e.clientY - r.top) / scale }; if (!running || reduce) draw(); });
    cv.addEventListener('pointerleave', () => { mouse = null; if (!running || reduce) draw(); });
  }
  new ResizeObserver(resize).observe(stage);
  new IntersectionObserver(es => {
    const need = root.offsetHeight > window.innerHeight * 0.85 ? 0.3 : 0.7;
    for (const e of es) { visible = e.isIntersecting; if (visible && !started && !window.__hold && e.intersectionRatio >= need) { started = true; if (!reduce) { auto = true; setRunning(true); } } }
    kick();
  }, { threshold: [0, 0.3, 0.7] }).observe(root);
  root.classList.add('js'); enter(0); if (reduce) settle(); resize();
  return { redraw: draw, durs: def.steps.map(x => x.dur), shot(i, tt) { auto = false; running = false; bPlay.classList.remove('on'); enter(i); settle(tt); draw(); } };
}

// ---------- sampling in the two-parameter toy ----------
// one batch gradient, in units of |G|: [along theta1, along theta2]
function sampleBatch(rng, L, B, kind, e, rows) {
  const nf = L - 3; let g1 = 0, g2 = 0;
  for (let i = 0; i < B; i++) {
    const r0 = rng() < Toy.p, r1 = rng() < Toy.p, r2 = rng() < Toy.p;
    const R = r0 && r1 && r2 ? 1 : 0;
    if (rows) rows.push(R);
    if (kind === 0) {
      let nA = 0, left = nf;
      while (left > 0) { const k = Math.min(30, left); let bits = Math.floor(rng() * 1073741824); if (k < 30) bits &= (1 << k) - 1; nA += pop(bits); left -= k; }
      const w = R - Toy.J; g1 += w * ((r0 ? 1 : 0) + (r1 ? 1 : 0) + (r2 ? 1 : 0) - 3 * Toy.p); g2 += w * (nA - nf * 0.5);
    } else {
      // learned critic: fillers before the end get weight e * x_t; the last token gets R - Vhat(s_L) = -e * (sum of earlier x_j)
      const d = Toy.deltas([r0, r1, r2]);
      g1 += d[0] * Toy.xFork(r0) + d[1] * Toy.xFork(r1) + d[2] * Toy.xFork(r2);
      let nA = 0; for (let j = 0; j < nf - 1; j++) if (rng() < 0.5) nA++;
      const xl = rng() < 0.5 ? 0.5 : -0.5;
      g2 += e * (nf - 1) * 0.25 - e * xl * (nA - (nf - 1) * 0.5);
    }
  }
  return [g1 / B / Toy.G1, g2 / B / Toy.G1];
}
function ageDots(dots, dt, fade) { let j = 0; for (let i = 0; i < dots.length; i++) { const d = dots[i]; d.a += dt; if (d.a < fade) dots[j++] = d; } dots.length = j; }
function drawDots(ctx, dots, color, cx, cy, S, fade, r) {
  ctx.fillStyle = color;
  for (const d of dots) { ctx.globalAlpha = 0.62 * (1 - d.a / fade); ctx.beginPath(); ctx.arc(cx - S + S * d.x, cy - S * d.y, r || 2.6, 0, 6.2832); ctx.fill(); }
  ctx.globalAlpha = 1;
}
function planeFrame(ctx, o, f) {
  rr(ctx, o.x, o.y, o.w, o.h, 6); ctx.fillStyle = C.soft; ctx.globalAlpha = 0.55; ctx.fill(); ctx.globalAlpha = 1;
  ctx.save(); rr(ctx, o.x, o.y, o.w, o.h, 6); ctx.clip();
  line(ctx, o.x, o.cy, o.x + o.w, o.cy, C.rule, 1); line(ctx, o.cx - o.S, o.y, o.cx - o.S, o.y + o.h, C.rule, 1);
}
// root-mean-square miss of an estimator: a circle around the tip of G, radius in units of |G|
function planeCircle(ctx, o, r, color, label) {
  ctx.beginPath(); ctx.setLineDash([5, 4]); ctx.arc(o.cx, o.cy, o.S * r, 0, 6.2832); ctx.strokeStyle = hexA(color, 0.85); ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]);
  if (label) { const a = -2.25, lx = o.cx + (o.S * r + 9) * Math.cos(a), ly = o.cy + (o.S * r + 9) * Math.sin(a); if (lx > o.x + 46 && ly > o.y + 14) T(ctx, label, lx, ly, { size: 11.5, color, align: 'right' }); }
}
// a patch of the plane's own background, so that a label stays readable where the circle or the dots pass behind it
function plate(ctx, x, y, w, h) { ctx.fillStyle = C.card; ctx.fillRect(x, y, w, h); ctx.fillStyle = C.soft; ctx.globalAlpha = 0.55; ctx.fillRect(x, y, w, h); ctx.globalAlpha = 1; }
function planeG(ctx, o, f) {
  { const w1 = f.lw('th1'), w2 = f.lw('th2'); if (w1) plate(ctx, o.x + o.w - 11 - w1, o.cy + 5, w1 + 6, 18); if (w2) plate(ctx, o.cx - o.S + 5, o.y + 5, w2 + 6, 18); }
  arrow(ctx, o.cx - o.S, o.cy, o.cx, o.cy, C.ink, 2.6);
  f.lab('G', o.cx - o.S * 0.5, o.cy + 15);
  f.lab('th1', o.x + o.w - 8, o.cy + 14); f.lab('th2', o.cx - o.S + 8, o.y + 14);
}

// ---------- Figure 1: a response is one draw ----------
const LS = [12, 24, 48, 96];
figs.draw = {
  W: 760, H: 380, narrow: { W: 384, H: 754 },
  init: () => ({ L: 12, B: 1, dots: [], rows: [1], rate: 1.3, fade: 14, acc: 0.6, ell: false, rowsT: 9, pulse: 9, rng: rng32(11) }),
  sl: {
    B: { get: s => Math.round(Math.log2(s.B)), set: (s, v) => { s.B = Math.pow(2, v); } },
    L: { get: s => LS.indexOf(s.L), set: (s, v) => { s.L = LS[v]; } },
  },
  onParam(s) { s.rate = 30; s.fade = 3; s.ell = true; s.rowsT = 9; },
  steps: [
    { dur: 7, enter: s => { s.L = 12; s.B = 1; s.rate = 1.3; s.fade = 14; s.dots = []; s.ell = false; s.acc = 0.7; } },
    { dur: 5, enter: s => { s.L = 12; s.B = 1; s.rate = 30; s.fade = 5; s.ell = true; } },
    { dur: 7, enter: s => { s.B = 1; s.rate = 30; s.fade = 3.5; s.ell = true; }, anim: (s, u) => { if (!s.user.L) s.L = u < 0.15 ? 12 : u < 0.5 ? 24 : 48; } },
    { dur: 8, enter: s => { s.L = 12; s.rate = 30; s.fade = 3; s.ell = true; s.dots = []; }, anim: (s, u) => { if (!s.user.B) s.B = Math.pow(2, Math.round(seg(u, 0.08, 0.9) * 6)); } },
  ],
  tick(s, dt) {
    ageDots(s.dots, dt, s.fade); s.acc += dt * s.rate; s.rowsT += dt; s.pulse += dt;
    while (s.acc >= 1) {
      s.acc -= 1; const keep = s.rate < 5 || s.rowsT > (s.B === 1 ? 0.9 : 0.45); const rows = keep ? [] : null;
      const g = sampleBatch(s.rng, s.L, s.B, 0, 0, rows);
      s.dots.push({ x: g[0], y: g[1], a: 0 });
      if (keep) { s.rows = rows; s.rowsT = 0; s.last = g; s.pulse = 0; }
    }
  },
  draw(ctx, s, f) {
    // left: the batch
    const X0 = 22, Y0 = 62, PW = 336, PH = 282, L = s.L, rows = s.rows, B = rows.length;
    T(ctx, B + (B > 1 ? ' responses' : ' response') + ' × ' + L + ' tokens', X0, 36, { size: 15, color: C.ink, w: 600 });
    const pitch = Math.min(24, PH / B), h = Math.max(1, pitch * (pitch > 4 ? 0.78 : 0.86)), cw = PW / L, fp = Toy.forkPos(L);
    if (B === 1) {
      const R = rows[0], h1 = 26;
      for (let t = 0; t < L; t++) { ctx.fillStyle = R ? C.ink : hexA(C.past, 0.6); ctx.fillRect(X0 + t * cw + 0.5, Y0, cw - 1, h1); }
      if (cw >= 12) { ctx.font = '600 14px ' + FONT; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = R ? C.card : C.ink; for (let t = 0; t < L; t++) ctx.fillText(R ? '+' : '\u2212', X0 + (t + 0.5) * cw, Y0 + h1 / 2 + 0.5); }
      ctx.fillStyle = C.ink; for (const k of fp) { const xm = X0 + (k - 0.5) * cw; ctx.beginPath(); ctx.moveTo(xm - 4, Y0 - 9); ctx.lineTo(xm + 4, Y0 - 9); ctx.lineTo(xm, Y0 - 3); ctx.closePath(); ctx.fill(); }
      f.lab('w', X0, Y0 + 60);
      T(ctx, sgn(R - Toy.J), X0 + f.lw('w') + 8, Y0 + 66, { size: 20, color: C.ink, w: 600 });
      T(ctx, R ? 'passed: every token gets the same +' : 'failed: every token gets the same \u2212', X0, Y0 + 92, { size: 13 });
    } else {
      for (let i = 0; i < B; i++) {
        const y = Y0 + i * pitch; ctx.fillStyle = rows[i] ? C.ink : hexA(C.past, 0.6);
        if (cw >= 5 && h >= 6) {
          for (let t = 0; t < L; t++) ctx.fillRect(X0 + t * cw + 0.5, y, cw - 1, h);
          ctx.fillStyle = C.card; for (const k of fp) { ctx.beginPath(); ctx.arc(X0 + (k - 0.5) * cw, y + h / 2, Math.min(3.2, h * 0.24, cw * 0.28), 0, 6.2832); ctx.fill(); }
        } else ctx.fillRect(X0, y, PW, h);
      }
    }
    const ly = 362; ctx.fillStyle = C.ink; ctx.fillRect(X0, ly - 9, 10, 10); T(ctx, 'passed', X0 + 15, ly, { size: 12 });
    ctx.fillStyle = hexA(C.past, 0.6); ctx.fillRect(X0 + 66, ly - 9, 10, 10); T(ctx, 'failed', X0 + 81, ly, { size: 12 });
    if (B === 1) { ctx.fillStyle = C.ink; ctx.beginPath(); ctx.moveTo(X0 + 131, ly - 8); ctx.lineTo(X0 + 139, ly - 8); ctx.lineTo(X0 + 135, ly - 2); ctx.closePath(); ctx.fill(); T(ctx, 'fork', X0 + 145, ly, { size: 12 }); }
    else if (cw >= 5 && pitch * 0.78 >= 6) { ctx.fillStyle = C.ink; ctx.fillRect(X0 + 130, ly - 9, 10, 10); ctx.fillStyle = C.card; ctx.beginPath(); ctx.arc(X0 + 135, ly - 4, 2.6, 0, 6.2832); ctx.fill(); T(ctx, 'fork', X0 + 145, ly, { size: 12 }); }
    // right: the gradient plane
    if (f.narrow) f.blk(-376, 372);
    const o = { x: 392, y: 14, w: 354, h: 352, cx: 569, cy: 190, S: 30 };
    planeFrame(ctx, o, f);
    const so = Toy.stats(L, Toy.masks.outcome);
    if (s.ell) planeCircle(ctx, o, Math.sqrt(so.nu / s.B), C.noise, 'rms miss');
    drawDots(ctx, s.dots, C.noise, o.cx, o.cy, o.S, s.fade, s.B >= 16 ? 2 : 2.5);
    if (s.last && s.pulse < 0.7 && s.rate < 5) { const px = o.cx - o.S + o.S * s.last[0], py = o.cy - o.S * s.last[1]; ctx.beginPath(); ctx.arc(px, py, 4 + 16 * s.pulse, 0, 6.2832); ctx.strokeStyle = hexA(C.noise, 1 - s.pulse / 0.7); ctx.lineWidth = 1.5; ctx.stroke(); }
    planeG(ctx, o, f); ctx.restore();
    { ctx.font = '400 12px ' + FONT; const tw = ctx.measureText('each dot: the gradient estimate from one batch').width; plate(ctx, o.x + 6, o.y + o.h - 23, tw + 8, 18); }
    T(ctx, 'each dot: the gradient estimate from one batch', o.x + 10, o.y + o.h - 10, { size: 12 });
  },
  read(s, o) { const nu = Toy.stats(s.L, Toy.masks.outcome).nu; o.B.textContent = s.B; o.L.textContent = s.L; o.nu.textContent = fnum(nu); o.snr.textContent = fnum(s.B / nu); },
};

// ---------- Figure 2: steps and masks ----------
const F2 = (() => {
  const L = 12, fp = Toy.forkPos(L), r = rng32(P.seed2), S = [];
  for (let i = 0; i < 4096; i++) {
    const right = [r() < Toy.p, r() < Toy.p, r() < Toy.p], fill = []; for (let j = 0; j < 9; j++) fill.push(r() < Toy.q);
    const d = Toy.deltas(right), x = new Float32Array(L), du = new Float32Array(L); let fi = 0;
    for (let t = 1; t <= L; t++) { const k = fp.indexOf(t); if (k >= 0) { x[t - 1] = Toy.xFork(right[k]); du[t - 1] = d[k]; } else x[t - 1] = (fill[fi++] ? 1 : 0) - Toy.q; }
    const V = new Float32Array(L + 1); V[0] = Toy.J; for (let t = 1; t <= L; t++) V[t] = V[t - 1] + du[t - 1];
    S.push({ d, x, du, V, R: Math.round(V[L]) });
  }
  const means = [], acc = new Float64Array(L * L); let n = 0;
  for (let j = 0; j <= 12; j++) { const target = 1 << j; for (; n < target; n++) { const s = S[n]; for (let t = 0; t < L; t++) for (let u = 0; u < L; u++) acc[t * L + u] += s.du[u] * s.x[t]; } means.push(Float32Array.from(acc, v => v / target)); }
  const nuCache = {};
  function nu(past, lam) { const key = past.toFixed(2) + '|' + lam.toFixed(3); if (!(key in nuCache)) nuCache[key] = Toy.stats(L, (t, u) => (u < t ? past : u > t ? Math.pow(lam, u - t) : 1)).nu; return nuCache[key]; }
  return { L, fp, S, means, nu };
})();
figs.steps = {
  W: 760, H: 540, narrow: { W: 470, H: 796 },
  init: () => ({ i: 0, j: 0, mode: 0, past: 1, lam: 1, st: 0, k: 0, seq: [0, 1], per: 3.2, grid: false, sum: false }),
  sl: {
    n: { get: s => (s.mode === 1 ? s.j : 0), set: (s, v) => { s.j = v; s.mode = 1; s.grid = true; s.sum = false; } },
    lam: { get: s => s.lam, set: (s, v) => { s.lam = v; s.past = 0; s.grid = true; s.sum = false; if (s.mode === 1) { s.mode = 0; s.st = 0; } } },
  },
  steps: [
    { dur: 6.4, enter: s => { s.mode = 0; s.grid = false; s.sum = false; s.past = 1; s.lam = 1; s.seq = [0, 1]; s.per = 3.2; s.i = 0; s.st = 0; s.k = 0; } },
    { dur: 6.4, enter: s => { s.mode = 0; s.grid = false; s.sum = true; s.past = 1; s.lam = 1; s.seq = [1, 0]; s.per = 3.2; s.i = 1; s.st = 0; s.k = 0; } },
    { dur: 7.5, enter: s => { s.mode = 0; s.grid = true; s.sum = false; s.past = 1; s.lam = 1; s.seq = [1, 0, 2]; s.per = 2.5; s.i = 1; s.st = 0; s.k = 0; } },
    { dur: 9, enter: s => { s.mode = 1; s.grid = true; s.sum = false; s.past = 1; s.lam = 1; s.j = 0; }, anim: (s, u) => { if (!s.user.n) s.j = Math.min(12, Math.floor(seg(u, 0.06, 0.94) * 12.999)); } },
    { dur: 7, enter: s => { s.mode = 0; s.grid = true; s.sum = false; s.past = 1; s.lam = 1; s.seq = [3, 4, 5, 6, 7, 8]; s.per = 1.75; s.i = 3; s.st = 0; s.k = 0; }, anim: (s, u) => { s.past = 1 - ease(seg(u, 0.12, 0.42)); } },
    { dur: 9, enter: s => { s.mode = 0; s.grid = true; s.sum = false; s.past = 0; s.lam = 1; s.seq = [9, 10, 11, 12, 13, 14, 15, 16]; s.per = 1.5; s.i = 9; s.st = 0; s.k = 0; }, anim: (s, u) => { if (!s.user.lam) s.lam = Math.round((1 - ease(seg(u, 0.15, 0.85))) * 100) / 100; } },
  ],
  tick(s, dt) { s.st += dt; if (s.mode === 0 && s.seq && s.st > s.per) { s.st = 0; s.k = (s.k + 1) % s.seq.length; s.i = s.seq[s.k]; } },
  draw(ctx, s, f) {
    const L = 12, c = 28, gx = 176, gy = 180, fp = F2.fp, sy = v => 140 - v * 100, sm = F2.S[s.i], N = f.narrow;
    if (N) f.blk(-86, 0);
    // value strip
    line(ctx, gx, sy(0), gx + L * c, sy(0), C.rule, 1); line(ctx, gx, sy(1), gx + L * c, sy(1), C.rule, 1);
    line(ctx, gx, sy(Toy.J), gx + L * c, sy(Toy.J), C.muted, 1, [3, 4]);
    T(ctx, '1', gx - 8, sy(1) + 4, { size: 11, align: 'right' }); T(ctx, '0', gx - 8, sy(0) + 4, { size: 11, align: 'right' });
    f.lab('V', gx - 14, 20); f.lab('ER', gx - 8, sy(Toy.J));
    function path(sm2, pr, color, w) {
      ctx.save(); ctx.beginPath(); ctx.rect(gx - 2, 20, pr * L * c + 4, 140); ctx.clip();
      ctx.beginPath(); ctx.moveTo(gx, sy(sm2.V[0]));
      for (let t = 1; t <= L; t++) { const xl = gx + (t - 1) * c, mid = xl + c / 2; ctx.lineTo(mid, sy(sm2.V[t - 1])); ctx.lineTo(mid, sy(sm2.V[t])); ctx.lineTo(xl + c, sy(sm2.V[t])); }
      ctx.strokeStyle = color; ctx.lineWidth = w; ctx.lineJoin = 'round'; ctx.stroke(); ctx.restore();
    }
    if (s.mode === 1) {
      const n = 1 << s.j, m = Math.min(n, 48); for (let i = 0; i < m; i++) path(F2.S[i], 1, hexA(C.ink, Math.max(0.07, 0.5 / Math.sqrt(m))), 1.6);
    } else {
      const pr = s.grid || reduce ? 1 : clamp(s.st / 1.5, 0, 1); path(sm, pr, C.ink, 2.4);
      if (pr >= 1) { if (N) T(ctx, sm.R ? 'R = 1' : 'R = 0', gx + L * c - 2, sy(sm.R) - 7, { size: 13, color: C.ink, w: 600, align: 'right' }); else T(ctx, sm.R ? 'R = 1' : 'R = 0', gx + L * c + 8, sy(sm.R) + 4, { size: 13, color: C.ink, w: 600 }); }
      if (s.sum) {
        let shownN = 0; const terms = []; const now = reduce ? 99 : s.st;
        for (let k = 0; k < 3; k++) {
          const d = sm.d[k]; if (Math.abs(d) < 1e-9) continue; const at = 0.6 + shownN * 0.45;
          if (now > at) { const mid = gx + (fp[k] - 0.5) * c, ya = sy(sm.V[fp[k]]), yb = sy(sm.V[fp[k] - 1]); T(ctx, sgn(d), d > 0 ? mid - 6 : mid + 7, d > 0 ? ya - 6 : (ya + yb) / 2 + 4, { size: 12.5, color: C.ink, w: 600, align: d > 0 ? 'right' : 'left' }); terms.push(d); }
          shownN++;
        }
        if (N) f.blk(-520, 452);
        f.lab('sum', 536, 84);
        if (terms.length) { let str = terms.map((d, i) => (i === 0 ? sgn(d) : (d < 0 ? '\u2212 ' : '+ ') + Math.abs(d).toFixed(2))).join(' '); if (terms.length === shownN && now > 0.6 + shownN * 0.45) str += '  =  ' + sgn(sm.R - Toy.J); T(ctx, str, 536, 118, { size: 15, color: C.ink, w: 600 }); }
        if (N) f.blk(-86, 0);
      }
    }
    // token strip
    for (let t = 1; t <= L; t++) { const isF = fp.indexOf(t) >= 0; ctx.fillStyle = isF ? C.ink : hexA(C.past, 0.5); ctx.fillRect(gx + (t - 1) * c + 3, 150, c - 6, 12); }
    if (!N) T(ctx, 'tokens · forks marked', gx + L * c + 8, 160, { size: 12 });
    // grid
    const gA = s.grid ? 1 : 0.35; ctx.globalAlpha = gA;
    for (let i = 0; i <= L; i++) { line(ctx, gx + i * c, gy, gx + i * c, gy + L * c, C.rule, 1); line(ctx, gx, gy + i * c, gx + L * c, gy + i * c, C.rule, 1); }
    line(ctx, gx, gy, gx + L * c, gy + L * c, C.rule, 1);
    for (let t = 1; t <= L; t++) { const isF = fp.indexOf(t) >= 0; T(ctx, String(t), gx - 8, gy + (t - 0.5) * c + 4, { size: 11, align: 'right', color: isF ? C.ink : C.muted, w: isF ? 600 : 400 }); if (isF) T(ctx, 'fork', gx - 30, gy + (t - 0.5) * c + 4, { size: 11, align: 'right', color: C.ink }); }
    f.lab('tok', gx - 36, gy - 12); if (N) f.lab('stp', gx + L * c - 46, 171); else f.lab('stp', gx + L * c + 8, gy + 10);
    T(ctx, 'future', gx + L * c - 8, gy + 16, { size: 11, align: 'right' }); T(ctx, 'past', gx + 8, gy + L * c - 8, { size: 11 });
    ctx.globalAlpha = 1;
    if (s.grid) {
      const n = s.mode === 1 ? 1 << s.j : 1, reveal = s.mode === 1 || reduce ? 1 : clamp(s.st / 0.5, 0, 1);
      const M = s.mode === 1 ? F2.means[s.j] : null;
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (let t = 0; t < L; t++) {
        if (t / L >= reveal) break;
        for (let u = 0; u < L; u++) {
          let v = M ? M[t * L + u] : sm.du[u] * sm.x[t]; if (Math.abs(v) < 1e-7) continue;
          const mult = u < t ? s.past : u > t ? Math.pow(s.lam, u - t) : 1; v *= mult; if (Math.abs(v) < 1e-4) continue;
          const col = u === t ? C.sig : u > t ? C.noise : C.past;
          let a = clamp(Math.abs(v) / 0.16, 0, 1); if (n === 1) a = 0.2 * Math.min(1, mult * 3) + 0.8 * a;
          ctx.fillStyle = hexA(col, a); ctx.fillRect(gx + u * c + 1.5, gy + t * c + 1.5, c - 3, c - 3);
          if (n === 1 && mult > 0.3) { ctx.font = '600 14px ' + FONT; ctx.fillStyle = a > 0.5 ? C.card : C.ink; ctx.fillText(v > 0 ? '+' : '−', gx + (u + 0.5) * c, gy + (t + 0.5) * c + 0.5); }
        }
      }
      for (const k of fp) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.strokeRect(gx + (k - 1) * c + 1, gy + (k - 1) * c + 1, c - 2, c - 2); }
      // right panel
      if (N) f.blk(-520, 312);
      const rx = 536;
      T(ctx, 'n = ' + n.toLocaleString('en-US'), rx, 236, { size: 26, color: C.ink, w: 600 });
      T(ctx, n === 1 ? 'one response' : 'responses averaged', rx, 256, { size: 12.5 });
      f.lab(s.past > 0.5 ? 'm_out' : s.lam > 0.995 ? 'm_base' : s.lam < 0.005 ? 'm_loc' : 'm_gae', rx, 300);
      const nu = F2.nu(s.past > 0.5 ? 1 : 0, s.lam); f.lab('nu', rx, 346);
      T(ctx, fnum(nu), rx + f.lw('nu') + 8, 354, { size: 24, color: C.ink, w: 600 });
      T(ctx, 'responses for SNR = 1', rx, 376, { size: 12.5 });
      const lg = [[C.sig, 'own step: signal'], [C.noise, 'future steps: noise'], [C.past, 'past steps: noise']];
      lg.forEach((e, i) => { ctx.fillStyle = e[0]; ctx.fillRect(rx, 418 + i * 22, 12, 12); T(ctx, e[1], rx + 19, 429 + i * 22, { size: 12.5 }); });
    }
  },
  read(s, o) { o.n.textContent = (s.mode === 1 ? 1 << s.j : 1).toLocaleString('en-US'); o.lam.textContent = s.lam.toFixed(2); },
};

// ---------- Figure 3: bias against noise ----------
figs.cross = {
  W: 760, H: 400, narrow: { W: 404, H: 776 },
  init: () => ({ B: 1, e: 0, od: [], cd: [], acc: 0, showC: false, rng: rng32(5), rng2: rng32(9), fade: 3 }),
  sl: {
    B: { get: s => Math.round(Math.log2(s.B)), set: (s, v) => { s.B = Math.pow(2, v); s.showC = true; } },
    e: { get: s => s.e, set: (s, v) => { s.e = v; s.showC = true; } },
  },
  steps: [
    { dur: 7, enter: s => { s.B = 1; s.e = 0; s.od = []; s.cd = []; s.showC = false; }, anim: (s, u) => { if (u > 0.4) s.showC = true; } },
    { dur: 6, enter: s => { s.B = 1; s.e = 0; s.showC = true; }, anim: (s, u) => { if (!s.user.e) s.e = Math.round(ease(seg(u, 0.15, 0.8)) * 5) / 100; } },
    { dur: 10, enter: s => { s.e = 0.05; s.showC = true; }, anim: (s, u) => { if (!s.user.B) s.B = Math.pow(2, Math.round(seg(u, 0.06, 0.94) * 10)); } },
  ],
  tick(s, dt) {
    ageDots(s.od, dt, s.fade); ageDots(s.cd, dt, s.fade); s.acc += dt * 30;
    while (s.acc >= 1) { s.acc -= 1; const g = sampleBatch(s.rng, 12, s.B, 0, 0, null); s.od.push({ x: g[0], y: g[1], a: 0 }); if (s.showC) { const h = sampleBatch(s.rng2, 12, s.B, 1, s.e, null); s.cd.push({ x: h[0], y: h[1], a: 0 }); } }
  },
  calc(s) { const so = Toy.stats(12, Toy.masks.outcome), sc = Toy.critic(12, s.e), G2 = Toy.G1 * Toy.G1; return { so, sc, snrO: B => G2 / (so.tr / B), snrC: B => G2 / (sc.b * sc.b + sc.tr / B), Bs: sc.b > 0 ? (so.tr - sc.tr) / (sc.b * sc.b) : Infinity }; },
  draw(ctx, s, f) {
    const o = { x: 14, y: 14, w: 386, h: 372, cx: 222, cy: 216, S: 56 }, k = figs.cross.calc(s);
    planeFrame(ctx, o, f);
    drawDots(ctx, s.od, C.noise, o.cx, o.cy, o.S, s.fade, s.B >= 16 ? 2.2 : 2.7);
    const by = o.cy - o.S * k.sc.b / Toy.G1, G2 = Toy.G1 * Toy.G1;
    planeCircle(ctx, o, Math.sqrt(k.so.tr / s.B / G2), C.noise);
    if (s.showC) planeCircle(ctx, o, Math.sqrt((k.sc.b * k.sc.b + k.sc.tr / s.B) / G2), C.sig);
    if (s.showC) drawDots(ctx, s.cd, C.sig, o.cx, o.cy, o.S, s.fade, s.B >= 16 ? 2.2 : 2.7);
    planeG(ctx, o, f);
    if (s.showC && k.sc.b > 1e-6) { arrow(ctx, o.cx, o.cy, o.cx, by, C.ink, 1.6, [4, 3]); f.lab('b', o.cx + 13, (o.cy + by) / 2); }
    ctx.restore();
    ctx.fillStyle = C.noise; ctx.beginPath(); ctx.arc(o.x + 16, o.y + o.h - 34, 4, 0, 6.2832); ctx.fill(); T(ctx, 'outcome weight', o.x + 26, o.y + o.h - 30, { size: 12.5 });
    if (s.showC) { ctx.fillStyle = C.sig; ctx.beginPath(); ctx.arc(o.x + 16, o.y + o.h - 15, 4, 0, 6.2832); ctx.fill(); T(ctx, s.e > 0 ? 'local credit, learned critic' : 'local credit, exact value', o.x + 26, o.y + o.h - 11, { size: 12.5 }); }
    T(ctx, 'B = ' + s.B, o.x + o.w - 12, o.y + 24, { size: 15, color: C.ink, w: 600, align: 'right' });
    // chart
    if (f.narrow) f.blk(-404, 388);
    const cx0 = 470, cx1 = 736, cy0 = 330, cy1 = 78, X = B => cx0 + (cx1 - cx0) * Math.log2(B) / 12, Y = v => cy0 + (cy1 - cy0) * v;
    f.lab('yt', cx0 - 4, 36);
    [0, 0.5, 1].forEach(v => { line(ctx, cx0, Y(v), cx1, Y(v), C.rule, 1); T(ctx, String(v), cx0 - 8, Y(v) + 4, { size: 11, align: 'right' }); });
    [1, 16, 256, 4096].forEach(B => T(ctx, String(B), X(B), cy0 + 17, { size: 11, align: 'center' }));
    f.lab('xt', (cx0 + cx1) / 2, cy0 + 36);
    function curve(fn, color) { ctx.beginPath(); for (let i = 0; i <= 120; i++) { const B = Math.pow(2, i / 10), v = fn(B), y = Y(v / (1 + v)); if (i) ctx.lineTo(X(B), y); else ctx.moveTo(X(B), y); } ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke(); }
    curve(k.snrO, C.noise); if (s.showC) curve(k.snrC, C.sig);
    if (s.showC && isFinite(k.Bs) && k.Bs >= 1 && k.Bs <= 4096) { line(ctx, X(k.Bs), cy0, X(k.Bs), cy1 - 8, C.muted, 1, [3, 4]); f.lab('Bs', X(k.Bs), cy1 - 18); }
    line(ctx, X(s.B), cy0, X(s.B), cy1, hexA(C.ink, 0.35), 1);
    const dot = (fn, color) => { const v = fn(s.B); ctx.beginPath(); ctx.arc(X(s.B), Y(v / (1 + v)), 5, 0, 6.2832); ctx.fillStyle = color; ctx.fill(); ctx.strokeStyle = C.card; ctx.lineWidth = 2; ctx.stroke(); };
    dot(k.snrO, C.noise); if (s.showC) dot(k.snrC, C.sig);
    if (s.showC && k.sc.b > 1e-6) { const cap = Toy.G1 * Toy.G1 / (k.sc.b * k.sc.b), yc = Y(cap / (1 + cap)); T(ctx, 'critic’s ceiling', cx1, yc + 15, { size: 11.5, color: C.sig, align: 'right' }); }
  },
  read(s, o) { const k = figs.cross.calc(s); o.B.textContent = s.B; o.e.textContent = s.e.toFixed(2); o.so.textContent = fnum(k.snrO(s.B)); o.sc.textContent = s.showC ? fnum(k.snrC(s.B)) : '–'; o.Bs.textContent = !s.showC ? '–' : isFinite(k.Bs) ? fnum(k.Bs) : '∞'; },
};

// ---------- Figure 4: length ----------
figs.len = {
  W: 760, H: 360, narrow: { W: 400, H: 360 }, hover: true,
  init: () => ({ p: [0, 0, 0, 0] }),
  sl: {},
  steps: [
    { dur: 2.6, enter: s => { s.p = [0, 0, 0, 0]; }, anim: (s, u) => { s.p[0] = ease(u); } },
    { dur: 2.6, enter: s => { s.p = [1, 0, 0, 0]; }, anim: (s, u) => { s.p[1] = ease(u); } },
    { dur: 3, enter: s => { s.p = [1, 1, 0, 0]; }, anim: (s, u) => { s.p[2] = ease(seg(u, 0, 0.6)); s.p[3] = ease(seg(u, 0.3, 1)); } },
  ],
  draw(ctx, s, f) {
    const N = f.narrow, x0 = N ? 46 : 86, x1 = N ? 318 : 540, y0 = 300, y1 = 34;
    const X = L => x0 + (x1 - x0) * (Math.log2(L) - 4) / 8, Y = b => y0 + (y1 - y0) * (Math.log10(b) - 3) / 3;
    [1e3, 1e4, 1e5, 1e6].forEach((b, i) => { line(ctx, x0, Y(b), x1, Y(b), C.rule, 1); T(ctx, (N ? ['1k', '10k', '100k', '1M'] : ['1,000', '10,000', '100,000', '1,000,000'])[i], x0 - 8, Y(b) + 4, { size: 11, align: 'right' }); });
    LEN.L.forEach(L => T(ctx, L.toLocaleString('en-US'), X(L), y0 + 17, { size: 11, align: 'center' }));
    f.lab('yl', N ? 8 : x0 - 70, 16); f.lab('xl', (x0 + x1) / 2, y0 + 38);
    // drawing order: r = 1, r = 0, r = 0.3, r = 0.1; one hue, darker for a better-informed critic
    const order = [3, 0, 2, 1], alpha = [1, 0.84, 0.68, 0.54], names = ['r = 0', 'r = 0.1', 'r = 0.3', 'r = 1'];
    let best = null;
    order.forEach((ri, oi) => {
      const pr = s.p[oi]; if (pr <= 0) return; const row = LEN.r[ri], col = hexA(C.sig, alpha[ri]);
      const pts = LEN.L.map((L, i) => [X(L), Y(row.B[i])]), tot = pts.length - 1, upto = pr * tot;
      ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i <= tot; i++) { if (i <= upto) ctx.lineTo(pts[i][0], pts[i][1]); else { const fr = upto - (i - 1); if (fr > 0) ctx.lineTo(pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * fr, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * fr); break; } }
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.stroke();
      pts.forEach((p, i) => { if (i <= upto + 1e-6) { ctx.beginPath(); ctx.arc(p[0], p[1], 4, 0, 6.2832); ctx.fillStyle = C.card; ctx.fill(); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.card; ctx.lineWidth = 2; ctx.stroke(); if (f.mouse) { const d = Math.hypot(f.mouse.x - p[0], f.mouse.y - p[1]); if (d < 22 && (!best || d < best.d)) best = { d, p, L: LEN.L[i], B: row.B[i], lab: names[ri] }; } } });
      if (pr >= 1) { const e = pts[tot]; T(ctx, names[ri], e[0] + 12, e[1] + 4, { size: 13, color: C.sig, w: 600 }); if (!N && ri === 3) T(ctx, 'misranks filler like forks', e[0] + 58, e[1] + 4, { size: 12 }); if (!N && ri === 0) T(ctx, 'knows filler is harmless', e[0] + 58, e[1] + 4, { size: 12 }); }
    });
    if (best) { const w = 150, bx = clamp(best.p[0] - w / 2, x0, Math.max(x0, (N ? 392 : 700) - w)), byy = best.p[1] - 52; rr(ctx, bx, byy, w, 40, 5); ctx.fillStyle = C.card; ctx.fill(); ctx.strokeStyle = C.rule; ctx.lineWidth = 1; ctx.stroke(); T(ctx, best.lab + ' · ' + best.L.toLocaleString('en-US') + ' tokens', bx + 9, byy + 16, { size: 11.5 }); T(ctx, 'B* = ' + best.B.toLocaleString('en-US'), bx + 9, byy + 32, { size: 12.5, color: C.ink, w: 600 }); }
  },
};

// ---------- Figure 5: policy gradient against search at one Go position ----------
const GO = (() => {
  const g = P.go, w = g.w, pi = [0.2, 0.2, 0.2, 0.2, 0.2], Q = w.map(x => 2 * x - 1), G = Q.map((x, i) => pi[i] * x), nG = Math.hypot.apply(null, G);
  const unit = v => { const n = Math.hypot.apply(null, v) || 1; return v.map(x => x / n); };
  const r = rng32(g.seed), S = [0, 0, 0, 0, 0], sums = [], games = []; let c = 0;
  for (let n = 1; n <= 100000; n++) { const a = Math.min(4, Math.floor(r() * 5)), z = r() < w[a] ? 1 : -1; if (n <= 12) games.push([a, z]); for (let i = 0; i < 5; i++) S[i] += z * ((i === a ? 1 : 0) - pi[i]); if (n === g.cps[c]) { sums.push(S.slice()); c++; } }
  const cos = v => v.reduce((s, x, i) => s + x * G[i], 0) / ((Math.hypot.apply(null, v) || 1) * nG);
  return { w, pi, uG: unit(G), uS: unit(g.ps.map((x, i) => x - pi[i])), sums, games, cos, unit, cps: g.cps, med: g.med, q25: g.q25, q75: g.q75, cosS: g.cosS, nu: g.nu };
})();
figs.go = {
  W: 760, H: 400, narrow: { W: 400, H: 690 },
  init: () => ({ mode: 0, gi: 0, st: 0, j: 0, search: false }),
  sl: { n: { get: s => s.j, set: (s, v) => { s.j = v; s.mode = 2; } } },
  steps: [
    { dur: 3, enter: s => { s.mode = 0; s.search = false; s.j = 0; } },
    { dur: 7.2, enter: s => { s.mode = 1; s.search = false; s.gi = 0; s.st = 0; s.j = 0; } },
    { dur: 10, enter: s => { s.mode = 2; s.search = false; s.j = 0; }, anim: (s, u) => { if (!s.user.n) s.j = Math.min(20, Math.floor(seg(u, 0.05, 0.95) * 20.999)); } },
    { dur: 5, enter: s => { s.mode = 2; s.search = true; s.j = 20; s.st = 0; } },
  ],
  tick(s, dt) { s.st += dt; if (s.mode === 1 && s.st > 0.9) { s.st = 0; s.gi = (s.gi + 1) % 8; } },
  draw(ctx, s, f) {
    const N = f.narrow, names = ['A', 'B', 'C', 'D', 'E'], tw = N ? 68 : 124, tg = N ? 6 : 14, tx = N ? 18 : 42, ty = 22, th = 76;
    const game = s.mode === 1 ? GO.games[s.gi] : null;
    for (let i = 0; i < 5; i++) {
      const x = tx + i * (tw + tg), hit = game && game[0] === i, px = N ? 8 : 12;
      rr(ctx, x, ty, tw, th, 6); ctx.fillStyle = hit ? hexA(C.noise, 0.12) : C.soft; ctx.fill(); if (hit) { ctx.strokeStyle = C.noise; ctx.lineWidth = 1.6; ctx.stroke(); }
      T(ctx, 'move ' + names[i], x + px, ty + 20, { size: N ? 11 : 12 });
      T(ctx, (N ? '' : 'wins ') + Math.round(GO.w[i] * 100) + '%', x + px, ty + 44, { size: 17, color: C.ink, w: 600 });
      T(ctx, hit ? (game[1] > 0 ? (N ? 'won' : 'played → won') : (N ? 'lost' : 'played → lost')) : (N ? 'prob 20%' : 'policy 20%'), x + px, ty + 64, { size: N ? 11 : 12, color: hit ? C.noise : C.muted, w: hit ? 600 : 400 });
    }
    if (N) T(ctx, 'winning chance of each move, and the policy’s probability', tx, ty + th + 16, { size: 11 });
    const bw = N ? 20 : 30, bg = N ? 9 : 14, yc = N ? 280 : 262, hh = 82, tyy = N ? 166 : 148;
    function bars(x0, title, vec, color, n) {
      T(ctx, title, x0, tyy, { size: 13, color: C.ink, w: 600 }); if (n) T(ctx, n, x0, tyy + 18, { size: N ? 11 : 12 });
      line(ctx, x0 - 6, yc, x0 + 5 * bw + 4 * bg + 6, yc, C.muted, 1);
      for (let i = 0; i < 5; i++) {
        const x = x0 + i * (bw + bg);
        if (vec) { const v = vec[i] * hh; ctx.fillStyle = color; if (ctx.roundRect && Math.abs(v) > 4) { ctx.beginPath(); ctx.roundRect(x, v > 0 ? yc - v : yc, bw, Math.abs(v), v > 0 ? [4, 4, 0, 0] : [0, 0, 4, 4]); ctx.fill(); } else ctx.fillRect(x, v > 0 ? yc - v : yc, bw, Math.abs(v)); }
        const g = GO.uG[i] * hh; line(ctx, x - 4, yc - g, x + bw + 4, yc - g, C.ink, 2.4);
        T(ctx, names[i], x + bw / 2, yc + hh + 22, { size: 12, align: 'center' });
      }
    }
    let vec = null, n = null;
    if (s.mode === 1) { const a = game[0], z = game[1]; vec = GO.unit(GO.pi.map((p, i) => z * ((i === a ? 1 : 0) - p))); n = 'one game'; }
    if (s.mode === 2) { vec = GO.unit(GO.sums[s.j]); n = 'mean of ' + GO.cps[s.j].toLocaleString('en-US') + (GO.cps[s.j] > 1 ? ' games' : ' game'); }
    bars(N ? 30 : 46, 'Policy gradient', vec, C.noise, n || 'no game played yet');
    ctx.globalAlpha = s.search ? 1 : 0.3; bars(N ? 222 : 304, 'Search', s.search ? GO.uS : null, C.sig, s.search ? (N ? 'one search' : 'one search of the position') : 'not used yet'); ctx.globalAlpha = 1;
    const ly = yc + hh + 54; line(ctx, N ? 30 : 46, ly - 4, N ? 54 : 70, ly - 4, C.ink, 2.4); T(ctx, 'direction of the true gradient', N ? 62 : 78, ly, { size: 12 });
    // alignment chart
    const ax0 = N ? 46 : 566, ax1 = N ? 376 : 738, ay0 = N ? 640 : 344, ay1 = N ? 486 : 176, X = n2 => ax0 + (ax1 - ax0) * Math.log10(n2) / 5, Y = v => ay0 + (ay1 - ay0) * clamp(v, 0, 1);
    f.lab('cos', ax0 - 4, ay1 - 26);
    [0, 0.5, 1].forEach(v => { line(ctx, ax0, Y(v), ax1, Y(v), C.rule, 1); T(ctx, String(v), ax0 - 7, Y(v) + 4, { size: 11, align: 'right' }); });
    [1, 100, 10000].forEach(n2 => T(ctx, n2.toLocaleString('en-US'), X(n2), ay0 + 16, { size: 11, align: 'center' }));
    T(ctx, 'games at this position', (ax0 + ax1) / 2, ay0 + 34, { size: 11.5, align: 'center' });
    if (s.mode === 2) {
      const J = s.j; ctx.beginPath(); for (let i = 0; i <= J; i++) ctx.lineTo(X(GO.cps[i]), Y(GO.q75[i])); for (let i = J; i >= 0; i--) ctx.lineTo(X(GO.cps[i]), Y(GO.q25[i])); ctx.closePath(); ctx.fillStyle = hexA(C.noise, 0.16); ctx.fill();
      ctx.beginPath(); for (let i = 0; i <= J; i++) { if (i) ctx.lineTo(X(GO.cps[i]), Y(GO.med[i])); else ctx.moveTo(X(GO.cps[i]), Y(GO.med[i])); } ctx.strokeStyle = C.noise; ctx.lineWidth = 2; ctx.stroke();
      ctx.beginPath(); ctx.arc(X(GO.cps[J]), Y(GO.med[J]), 4.5, 0, 6.2832); ctx.fillStyle = C.noise; ctx.fill(); ctx.strokeStyle = C.card; ctx.lineWidth = 2; ctx.stroke();
    }
    if (s.search) { line(ctx, ax0, Y(GO.cosS), ax1, Y(GO.cosS), C.sig, 2); T(ctx, 'one search: ' + GO.cosS.toFixed(2), ax0 + 4, Y(GO.cosS) - 7, { size: 12, color: C.sig, w: 600 }); }
  },
  read(s, o) { o.n.textContent = GO.cps[s.j].toLocaleString('en-US'); o.cp.textContent = s.mode === 2 ? GO.med[s.j].toFixed(2) : '–'; o.cs.textContent = s.search ? GO.cosS.toFixed(2) : '–'; },
};

// ---------- Figure 6: reusing stored responses ----------
// Today's policy is the old one with both logits shifted by d. Second moments of the per-token ratio, exact.
function ratioMoments(d) {
  const lg = x => Math.log(x / (1 - x)), sg = x => 1 / (1 + Math.exp(-x)), p1 = sg(lg(Toy.p) + d), q1 = sg(lg(Toy.q) + d);
  return { p1, q1, fork: p1 * p1 / Toy.p + (1 - p1) * (1 - p1) / (1 - Toy.p), fill: q1 * q1 / Toy.q + (1 - q1) * (1 - q1) / (1 - Toy.q) };
}
// Exact noise scales at today's policy: outcome-weight estimate from fresh responses (on), and from
// stored responses of the old policy reweighted by the ratio (is). mult = how much the ratio multiplies the noise.
function isNoise(L, d) {
  const m = ratioMoments(d), p0 = Toy.p, q0 = Toy.q, p1 = m.p1, q1 = m.q1, n = L - 3, b = p1 * p1 * p1, G = 3 * b * (1 - p1);
  let A0 = 0, A1 = 0, B1 = 0;
  for (let o = 0; o < 8; o++) {
    let pm = 1, pt = 1, SF = 0, all = true;
    for (let k = 0; k < 3; k++) { const r = !!(o >> k & 1); pm *= r ? p0 : 1 - p0; pt *= r ? p1 : 1 - p1; SF += (r ? 1 : 0) - p1; if (!r) all = false; }
    const w = (all ? 1 : 0) - b, rho = pt / pm;
    A0 += pm * rho * rho * w * w; A1 += pm * rho * rho * w * w * SF * SF; B1 += pt * w * w * SF * SF;
  }
  const rA = q1 / q0, rB = (1 - q1) / (1 - q0), xA = 1 - q1, xB = -q1;
  const a = q0 * rA * rA * xA * xA + (1 - q0) * rB * rB * xB * xB, c = q0 * rA * rA * xA + (1 - q0) * rB * rB * xB;
  const fill2 = n * a * Math.pow(m.fill, n - 1) + n * (n - 1) * c * c * Math.pow(m.fill, n - 2);
  const trIS = A1 * Math.pow(m.fill, n) + A0 * fill2 - G * G, trOn = B1 - G * G + b * (1 - b) * n * q1 * (1 - q1);
  return { nuIS: trIS / (G * G), nuOn: trOn / (G * G), mult: trIS / trOn };
}
const LS6 = [12, 24, 48, 96, 192, 384, 768];
// 64 responses written by the old policy; each is one long response, read at seven lengths
function makeStore(seed) {
  const r = rng32(seed), rows = [];
  for (let i = 0; i < 64; i++) {
    const right = [r() < Toy.p, r() < Toy.p, r() < Toy.p], cum = []; let nA = 0, k = 0;
    for (let j = 1; j <= 765; j++) { if (r() < Toy.q) nA++; if (j === LS6[k] - 3) { cum.push(nA); k++; } }
    rows.push({ nr: (right[0] ? 1 : 0) + (right[1] ? 1 : 0) + (right[2] ? 1 : 0), cum });
  }
  return rows;
}
// normalized ratio weights of the stored responses at length index idx and drift d, and their effective count
function storeWeights(rows, idx, d) {
  const m = ratioMoments(d), nf = LS6[idx] - 3, lr = Math.log(m.p1 / Toy.p), lw = Math.log((1 - m.p1) / (1 - Toy.p)), la = Math.log(m.q1 / Toy.q), lb = Math.log((1 - m.q1) / (1 - Toy.q));
  const lg = rows.map(x => x.nr * lr + (3 - x.nr) * lw + x.cum[idx] * la + (nf - x.cum[idx]) * lb), mx = Math.max.apply(null, lg), w = lg.map(v => Math.exp(v - mx));
  let s1 = 0; for (const v of w) s1 += v;
  return { w, top: 1 / s1 };
}
// binomial probabilities for n trials at probability q, computed in logs
function binomPmf(n, q) { const out = new Float64Array(n + 1), lq = Math.log(q), l1 = Math.log(1 - q); let lc = 0; for (let a = 0; a <= n; a++) { if (a > 0) lc += Math.log((n - a + 1) / a); out[a] = Math.exp(lc + a * lq + (n - a) * l1); } return out; }
// The store against today's policy. A response's probability under either policy depends only on (forks right, A among
// the filler), so the overlap of the two response distributions, 1 - total variation, is exact from those counts.
function gap6(L, d) {
  const m = ratioMoments(d), n = L - 3, fm = binomPmf(n, Toy.q), ft = binomPmf(n, m.q1), km = binomPmf(3, Toy.p), kt = binomPmf(3, m.p1);
  let ov = 0; for (let k = 0; k <= 3; k++) for (let a = 0; a <= n; a++) ov += Math.min(km[k] * fm[a], kt[k] * ft[a]);
  return { n, fm, ft, overlap: ov, q1: m.q1, zt: (m.q1 - Toy.q) * n / Math.sqrt(n * Toy.q * (1 - Toy.q)) };
}
// Stored responses used without the full ratio, exact. pt: each token's score at today's policy times its own ratio.
// sc: score centering, scores centred at the old policy and no ratio. Both use the outcome weight R - (the store's pass rate).
// bias = mean along theta_1 over today's gradient, minus 1 (the mean along theta_2 is zero); mult = variance over that of fresh responses.
function cutStats(L, d) {
  const m = ratioMoments(d), p0 = Toy.p, q0 = Toy.q, p1 = m.p1, q1 = m.q1, n = L - 3, J0 = p0 * p0 * p0, Jt = p1 * p1 * p1, Gt = 3 * Jt * (1 - p1), G0 = 3 * J0 * (1 - p0);
  let s2 = 0, pt2 = 0, w2 = 0;
  for (let o = 0; o < 8; o++) {
    let pm = 1, S0 = 0, Sr = 0, all = true;
    for (let k = 0; k < 3; k++) { const r = !!(o >> k & 1); pm *= r ? p0 : 1 - p0; S0 += (r ? 1 : 0) - p0; Sr += (r ? p1 / p0 : (1 - p1) / (1 - p0)) * ((r ? 1 : 0) - p1); if (!r) all = false; }
    const w = (all ? 1 : 0) - J0; s2 += pm * w * w * S0 * S0; pt2 += pm * w * w * Sr * Sr; w2 += pm * w * w;
  }
  const a = q0 * Math.pow(q1 / q0 * (1 - q1), 2) + (1 - q0) * Math.pow((1 - q1) / (1 - q0) * q1, 2), trOn = isNoise(L, d).nuOn * Gt * Gt;
  const mPT = 3 * p0 * p0 * p1 * (1 - p1), trSC = s2 - G0 * G0 + w2 * n * q0 * (1 - q0), trPT = pt2 - mPT * mPT + w2 * n * a;
  return { biasSC: G0 / Gt - 1, biasPT: mPT / Gt - 1, multSC: trSC / trOn, multPT: trPT / trOn };
}
const F6 = { rows: makeStore(P.seed6), pk: {} };
F6.kept = F6.rows.filter(x => x.nr === 3).length;
// layout of the left panel: x = share of A among the filler, in units of the store's spread at that length
function geo6(N) { const ax = N ? 16 : 22, x1 = N ? 384 : 520, pps = (x1 - ax) / 11.3, D = N ? 11 : 14; return { ax, x1, pps, X0: ax + 3.3 * pps, yb: N ? 224 : 236, D, hk: 64 * D * D / pps, hmax: N ? 118 : 138 }; }
// the 64 stored responses as a histogram of dots. A response's share of A takes one of n + 1 values; the dots
// at one value are spread evenly over that value's cell, then every dot drops into a column one dot wide.
function pack6(idx, N) {
  const key = (N ? 'n' : 'w') + idx; if (F6.pk[key]) return F6.pk[key];
  const g = geo6(N), n = LS6[idx] - 3, sd = Math.sqrt(n * Toy.q * (1 - Toy.q)), cell = g.pps / sd, D = g.D, by = {}, xs = new Array(64), hs = new Array(64), fill = {};
  F6.rows.forEach((r, i) => { (by[r.cum[idx]] = by[r.cum[idx]] || []).push(i); });
  const order = [];
  for (const a in by) by[a].forEach((i, k) => { order.push({ i, x: (a - n * Toy.q) * cell + cell * ((k + 0.5) / by[a].length - 0.5) }); });
  order.sort((u, v) => u.x - v.x || u.i - v.i);
  const cols = {};
  for (const o of order) { const c = Math.round(o.x / D); (cols[c] = cols[c] || []).push(o.i); xs[o.i] = c * D; }
  return (F6.pk[key] = { xs, cols: Object.keys(cols).map(c => cols[c]) });
}
// where each dot should be and how large: area = share of the weight under the full ratio, equal otherwise
function target6(s) {
  const g = geo6(s.N), pk = pack6(s.idx, s.N), r0 = g.D / 2, sw = s.mode === 0 ? storeWeights(F6.rows, s.idx, s.d) : null;
  let r = F6.rows.map((x, i) => (sw ? r0 * Math.sqrt(64 * sw.w[i] * sw.top) : r0)); const hs = new Array(64);
  if (sw) { let tall = 0; for (const col of pk.cols) tall = Math.max(tall, col.reduce((a, i) => a + 2 * r[i], 0)); const fit = Math.min(1, g.hmax / tall); r = r.map(v => Math.max(1.2, v * fit)); }
  for (const col of pk.cols) { let acc = 0; for (const i of col) { hs[i] = acc + r[i]; acc += 2 * r[i]; } }
  return { xs: pk.xs, hs, r, top: sw ? sw.top : 0 };
}
figs.sft = {
  W: 760, H: 384, narrow: { W: 400, H: 608 },
  init: () => { const s = { idx: 0, d: 0, mode: 0, N: false, cT: 0, fT: 0 }, t = target6(s); s.bx = t.xs.slice(); s.bh = t.hs.slice(); s.br = t.r.slice(); return s; },
  sl: { L: { get: s => s.idx, set: (s, v) => { s.idx = v; } }, d: { get: s => s.d, set: (s, v) => { s.d = v; } } },
  steps: [
    { dur: 7, enter: s => { s.idx = 0; s.d = 0; s.mode = 0; }, anim: (s, u) => { if (!s.user.d) s.d = Math.round(ease(seg(u, 0.25, 0.8)) * 20) / 100; } },
    { dur: 10, enter: s => { s.idx = 0; s.d = 0.2; s.mode = 0; }, anim: (s, u) => { if (!s.user.L) s.idx = Math.min(6, Math.floor(seg(u, 0.08, 0.88) * 6.999)); } },
    { dur: 7, enter: s => { s.idx = 6; s.d = 0.2; s.mode = 1; } },
    { dur: 7, enter: s => { s.idx = 6; s.d = 0.2; s.mode = 2; } },
  ],
  tick(s, dt) {
    const t = target6(s), k = Math.min(1, dt * 6), k2 = Math.min(1, dt * 4);
    for (let i = 0; i < 64; i++) { s.bx[i] += (t.xs[i] - s.bx[i]) * k; s.bh[i] += (t.hs[i] - s.bh[i]) * k; s.br[i] += (t.r[i] - s.br[i]) * k; }
    s.cT += ((s.mode === 1 ? 1 : 0) - s.cT) * k2; s.fT += ((s.mode === 2 ? 1 : 0) - s.fT) * k2;
  },
  draw(ctx, s, f) {
    const N = f.narrow; if (s.N !== N) { s.N = N; const t = target6(s); s.bx = t.xs.slice(); s.bh = t.hs.slice(); s.br = t.r.slice(); }
    const g = geo6(N), L = LS6[s.idx], gp = gap6(L, s.d), n = gp.n, sd = Math.sqrt(n * Toy.q * (1 - Toy.q)), X = a => g.X0 + (a - n * Toy.q) / sd * g.pps, Hc = v => g.yb - v * sd * g.hk;
    const a0 = Math.max(0, Math.ceil(n * Toy.q - 3.3 * sd)), a1 = Math.min(n, Math.floor(n * Toy.q + 8 * sd)), xT = g.X0 + gp.zt * g.pps, r0 = g.D / 2, tA = 1 - 0.72 * s.fT;
    T(ctx, 'Stored responses against today’s policy', g.ax, N ? 28 : 30, { size: 14, color: C.ink, w: 600 });
    // legend
    { const y = N ? 48 : 52; ctx.fillStyle = hexA(C.past, 0.45); ctx.fillRect(g.ax, y - 9, 12, 10); T(ctx, 'the store, written by μ', g.ax + 18, y, { size: 12 });
      const x2 = N ? g.ax : g.ax + 176, y2 = N ? 64 : y; ctx.globalAlpha = tA; line(ctx, x2, y2 - 4, x2 + 12, y2 - 4, C.ink, 2); T(ctx, 'what today’s policy writes', x2 + 18, y2, { size: 12 }); ctx.globalAlpha = 1; }
    const ky = N ? 83 : 72;
    if (s.mode === 0) f.lab('rho', g.ax, ky - 4);
    if (s.fT > 0.02) { ctx.globalAlpha = s.fT; ctx.beginPath(); ctx.arc(g.ax + 6, ky - 4, 5, 0, 6.2832); ctx.fillStyle = C.sig; ctx.fill(); T(ctx, 'kept by the filter', g.ax + 18, ky, { size: 12 }); ctx.globalAlpha = 1; }
    // the two distributions and their overlap
    ctx.save(); ctx.beginPath(); ctx.rect(g.ax - 2, 0, g.x1 - g.ax + 4, g.yb); ctx.clip();
    const path = fn => { ctx.beginPath(); ctx.moveTo(X(a0), g.yb); for (let a = a0; a <= a1; a++) ctx.lineTo(X(a), Hc(fn(a))); ctx.lineTo(X(a1), g.yb); };
    path(a => gp.fm[a]); ctx.fillStyle = hexA(C.past, 0.2); ctx.fill();
    ctx.globalAlpha = tA; path(a => Math.min(gp.fm[a], gp.ft[a])); ctx.fillStyle = hexA(C.ink, 0.13); ctx.fill();
    ctx.beginPath(); for (let a = a0; a <= a1; a++) { if (a === a0) ctx.moveTo(X(a), Hc(gp.ft[a])); else ctx.lineTo(X(a), Hc(gp.ft[a])); } ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.stroke(); ctx.globalAlpha = 1;
    ctx.beginPath(); for (let a = a0; a <= a1; a++) { if (a === a0) ctx.moveTo(X(a), Hc(gp.fm[a])); else ctx.lineTo(X(a), Hc(gp.fm[a])); } ctx.strokeStyle = hexA(C.past, 0.9); ctx.lineWidth = 1.5; ctx.stroke();
    ctx.restore();
    // axis
    line(ctx, g.ax, g.yb, g.x1, g.yb, C.rule, 1); line(ctx, g.X0, g.yb, g.X0, g.yb + 5, C.muted, 1); ctx.globalAlpha = tA; line(ctx, xT, g.yb, xT, g.yb + 5, C.ink, 1); ctx.globalAlpha = 1;
    { const sep = xT - g.X0, far = sep >= 46, same = s.d === 0, lt = Math.round(gp.q1 * 100) + '% A';
      T(ctx, '50% A', far || same ? g.X0 : g.X0 + sep / 2 - 4, g.yb + 18, { size: 11.5, align: far || same ? 'center' : 'right' });
      if (!same) { ctx.globalAlpha = tA; T(ctx, lt, far ? xT : g.X0 + sep / 2 + 4, g.yb + 18, { size: 11.5, color: C.ink, align: far ? 'center' : 'left' }); ctx.globalAlpha = 1; } }
    T(ctx, 'share of A among the filler tokens', g.ax, g.yb + 35, { size: 11 });
    // the 64 stored responses
    const ord = F6.rows.map((x, i) => i).sort((a, b) => s.br[a] - s.br[b]);
    for (const i of ord) {
      const r = s.br[i], cx = g.X0 + s.bx[i], cy = g.yb - s.bh[i], keep = F6.rows[i].nr === 3;
      ctx.beginPath(); ctx.arc(cx, cy, r > 3 ? r - 0.6 : r, 0, 6.2832);
      if (s.mode === 0) { ctx.fillStyle = hexA(C.noise, r > r0 * 1.6 ? 0.78 : 0.92); ctx.fill(); if (r > 3) { ctx.strokeStyle = C.card; ctx.lineWidth = 1; ctx.stroke(); } }
      else if (s.mode === 2 && !keep) { ctx.fillStyle = C.card; ctx.fill(); ctx.strokeStyle = hexA(C.past, 0.7); ctx.lineWidth = 1.2; ctx.stroke(); }
      else { ctx.fillStyle = s.mode === 2 ? C.sig : hexA(C.past, 0.95); ctx.fill(); ctx.strokeStyle = C.card; ctx.lineWidth = 1; ctx.stroke(); }
    }
    // what is left uncorrected when the product is cut
    if (s.cT > 0.02 && s.d > 0) { ctx.globalAlpha = s.cT; let top = 0.4 * g.hk; for (let i = 0; i < 64; i++) top = Math.max(top, s.bh[i] + s.br[i]); const ya = g.yb - top - 12, mid = clamp((g.X0 + xT) / 2, g.ax + 62, g.x1 - 62);
      if (xT - g.X0 > 26) arrow(ctx, g.X0, ya, xT - 2, ya, C.ink, 1.6);
      T(ctx, 'left uncorrected: bias', mid, ya - 8, { size: 12, color: C.ink, w: 600, align: 'center' }); ctx.globalAlpha = 1; }
    // readouts
    { const y = g.yb + (N ? 74 : 72), ov = Math.round(gp.overlap * 100) + '%'; T(ctx, ov, g.ax, y, { size: 22, color: C.ink, w: 600 }); const w1 = ctx.measureText(ov).width + 8; T(ctx, 'overlap with today’s policy', g.ax + w1, y, { size: 12.5 });
      const bx = N ? g.ax : g.ax + 252, by = N ? y + 28 : y;
      if (s.mode === 0) { const tp = Math.round(target6(s).top * 100) + '%'; T(ctx, tp, bx, by, { size: 22, color: C.ink, w: 600 }); const w2 = ctx.measureText(tp).width + 8; T(ctx, 'of the weight on one response', bx + w2, by, { size: 12.5 }); }
      else if (s.mode === 1) T(ctx, 'every response counts once', bx, by, { size: 13.5, color: C.ink, w: 600 });
      else { const kp = String(F6.kept); T(ctx, kp, bx, by, { size: 22, color: C.ink, w: 600 }); const w2 = ctx.measureText(kp).width + 8; T(ctx, 'of 64 kept, each counts once', bx + w2, by, { size: 12.5 }); }
      T(ctx, '64 stored responses, ' + L + ' tokens each', g.ax, (N ? by : y) + 24, { size: 12 }); }
    // chart: what each use of the store does to the noise, against length (log scale against a linear one)
    const cx0 = N ? 58 : 580, cx1 = N ? 378 : 742, cy1 = N ? 414 : 84, cy0 = N ? 558 : 312, CX = l => cx0 + (cx1 - cx0) * (l - 12) / 756, Yl = e => cy0 + (cy1 - cy0) * e / 8, Y = v => Yl(clamp(Math.log10(v), 0, 8));
    f.lab('y6', cx0 - 36, cy1 - 30);
    [0, 2, 4, 6, 8].forEach(k => { line(ctx, cx0, Yl(k), cx1, Yl(k), C.rule, 1); T(ctx, k ? '10' : '1', cx0 - (k ? 13 : 8), Yl(k) + 4, { size: 11, align: 'right' }); if (k) T(ctx, String(k), cx0 - 12, Yl(k) - 3, { size: 8.5 }); });
    [12, 192, 384, 768].forEach(l => T(ctx, String(l), CX(l), cy0 + 17, { size: 11, align: 'center' })); T(ctx, 'length, tokens', (cx0 + cx1) / 2, cy0 + 35, { size: 11.5, align: 'center' });
    ctx.save(); ctx.beginPath(); ctx.rect(cx0, cy1 - 2, cx1 - cx0 + 2, cy0 - cy1 + 4); ctx.clip();
    ctx.beginPath(); for (let l = 12; l <= 768; l += 6) { const y = Yl(Math.log10(isNoise(l, s.d).mult)); if (l === 12) ctx.moveTo(CX(l), y); else ctx.lineTo(CX(l), y); } ctx.strokeStyle = C.noise; ctx.lineWidth = 2; ctx.stroke();
    ctx.restore();
    const vL = isNoise(L, s.d).mult; line(ctx, CX(L), cy0, CX(L), cy1, hexA(C.ink, 0.3), 1);
    if (vL <= 1e8) { ctx.beginPath(); ctx.arc(CX(L), Y(vL), 5, 0, 6.2832); ctx.fillStyle = C.noise; ctx.fill(); ctx.strokeStyle = C.card; ctx.lineWidth = 2; ctx.stroke(); }
    ctx.font = '600 11.5px ' + FONT; { const tw = ctx.measureText('full ratio').width; ctx.fillStyle = hexA(C.card, 0.88); ctx.fillRect(cx0 + 5, cy1 + 3, tw + 6, 16); } T(ctx, 'full ratio', cx0 + 8, cy1 + 15, { size: 11.5, color: C.noise, w: 600 });
    const flat = (a, v, col, txt) => { if (a < 0.02) return; ctx.globalAlpha = a; line(ctx, cx0, Y(v), cx1, Y(v), col, 2.4); ctx.beginPath(); ctx.arc(CX(L), Y(v), 5, 0, 6.2832); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.card; ctx.lineWidth = 2; ctx.stroke(); T(ctx, txt, cx1, Y(v) - 9, { size: 11.5, color: col, align: 'right', w: 600 }); ctx.globalAlpha = 1; };
    { const mc = cutStats(L, s.d).multSC; flat(s.cT, mc, C.ink, 'per-token or no ratio: ×' + mc.toFixed(1)); }
    flat(s.fT, 1, C.sig, 'filter, then imitate: ×1');
  },
  read(s, o) { const L = LS6[s.idx], v = isNoise(L, s.d).mult; o.L.textContent = L; o.d.textContent = s.d.toFixed(2); o.ov.textContent = Math.round(gap6(L, s.d).overlap * 100) + '%'; o.mult.textContent = '×' + (v < 100 ? v.toFixed(v < 10 ? 2 : 1) : v < 1e6 ? Math.round(v).toLocaleString('en-US') : v.toExponential(1).replace('e+', '·10^')); },
};

// ---------- boot ----------
const live = {};
document.querySelectorAll('.fig[data-fig]').forEach(el => { const d = figs[el.dataset.fig]; if (d) live[el.dataset.fig] = makeFig(el, d); });
const redrawAll = () => { readColors(); for (const k in live) live[k].redraw(); };
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redrawAll);
// a host site may switch theme with a class or an attribute on <html> or <body>
if (window.MutationObserver) { const mo = new MutationObserver(redrawAll); for (const el of [document.documentElement, document.body]) if (el) mo.observe(el, { attributes: true, attributeFilter: ['class', 'data-theme', 'data-bs-theme', 'style'] }); }
if (document.fonts && document.fonts.ready) document.fonts.ready.then(redrawAll);
window.__figs = live;
})();
