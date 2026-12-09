import { YieldTable, MLP, DEFAULT, receptors, fieldDir, sense, decode, angDiff, trainSteps, mulberry32, NTH, dipole, flightInit, flightStep } from './compass.js?v=4';

const $ = (s) => document.querySelector(s), deg = Math.PI / 180, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const [yj, dj, R] = await Promise.all(['data/yield.json', 'data/decoder.json', 'data/results.json'].map(u => fetch(u).then(r => r.json())));
const table = new YieldTable(yj), rec = receptors(DEFAULT.n), N = DEFAULT.n;
let net = MLP.fromJSON(dj);
const rng = mulberry32(2026), x = new Float64Array(N), curve = new Float64Array(NTH);

// ---- state -------------------------------------------------------------------------------------------------------
const S = { psi: 40 * deg, lat: 50, fieldX: 1, logM: 7, tau: 1, kr: 0, polarity: 1, invert: false, boost: true, scan: true, exp: 'normal', rule: 'fixed', training: 0 };
const hist = [];                                   // recent decoded bearings (error vs truth)
const field = () => { const d = dipole(S.lat); return { inc: d.inc, B: d.B * S.fieldX }; };
const truth = () => { const f = field(); let down = f.inc >= 0; if (S.invert) down = !down; return { poleward: down ? S.psi : S.psi + Math.PI, f }; };   // bearing of the dipping end

// ---- controls ----------------------------------------------------------------------------------------------------
const SL = [
  ['lat', 'LATITUDE', -80, 80, 1, v => `${v}° · dip ${(dipole(v).inc / deg).toFixed(0)}°`],
  ['fieldX', 'FIELD', 0.1, 3, 0.05, v => `${(dipole(S.lat).B * v).toFixed(0)} µT`],
  ['logM', 'LIGHT', 3, 9, 0.1, v => `10^${(+v).toFixed(1)} pairs / receptor`],
  ['tau', 'PAIR LIFETIME', -1, 1, 0.02, v => `${Math.pow(10, v).toFixed(2)} µs`, true],
  ['kr', 'SPIN NOISE', 0, 9, 0.1, v => `${(+v).toFixed(1)} / µs`],
];
const ctl = $('#ctl');
for (const [k, name, lo, hi, step, fmt, log] of SL) {
  const d = document.createElement('div'); d.className = 'sl';
  d.innerHTML = `<label>${name} <b></b></label><input type="range" min="${lo}" max="${hi}" step="${step}">`;
  const inp = d.querySelector('input'), out = d.querySelector('b');
  const sync = () => { inp.value = log ? Math.log10(S[k]) : S[k]; out.textContent = fmt(+inp.value); };
  inp.addEventListener('input', () => { S[k] = log ? Math.pow(10, +inp.value) : +inp.value; hist.length = 0; setExp(null); syncAll(); });
  d._sync = sync; ctl.appendChild(d);
}
const syncAll = () => { for (const d of ctl.children) d._sync(); };

const r1 = v => (+v).toFixed(1), r0 = v => (+v).toFixed(0);
const fx3 = R.fieldStrength.find(f => f.B === 150), nz = R.relaxation.at(-1);
const EXPS = {
  normal: ['Normal', {}, `A small neural net reads the faint pattern and finds the pole: <b>${r1(R.baseline.medianErr)}°</b> median error.`],
  polarity: ['Flip N ↔ S', { polarity: -1 }, `Reverse the whole field: the pattern is identical, so the bird flies on. Real robins ignore polarity too.`, 1],
  vertical: ['Invert vertical', { invert: true }, `Flip only the vertical part: the decoded pole jumps <b>${r0(R.verticalInverted.vsTrue.medianErr)}°</b>. Robins turned around in exactly this test (1972).`, 1],
  equator: ['Equator', { lat: 0 }, `Field lines lie flat: both ends look the same. Confidence falls to <b>${R.horizontalField.conf.toFixed(2)}</b> and the answer is a coin flip.`],
  strong: ['Field ×3', { fieldX: 3 }, `Three times the field and this model still reads it (<b>${r1(fx3.medianErr)}°</b>). Real robins fail beyond about ±25%, so the model is missing something.`],
  noise: ['Spin noise', { kr: 9 }, `Scramble the spins faster than the pair lives: contrast drops <b>${r0(R.relaxation[0].contrast / nz.contrast)}×</b> and the error grows to <b>${r1(nz.medianErr)}°</b>.`],
  dark: ['Dim light', { logM: 3.5 }, `Fewer radical pairs means more shot noise. At 10³ pairs per receptor the error is <b>${r0(R.noise[0].medianErr)}°</b>; at 10⁶ it is <b>${r1(R.noise[3].medianErr)}°</b>.`],
};
const exps = $('#exps');
for (const [k, [name]] of Object.entries(EXPS)) { const b = document.createElement('button'); b.className = 'pill'; b.textContent = name.toUpperCase(); b.dataset.k = k; b.onclick = () => setExp(k); exps.appendChild(b); }
function setExp(k) {
  if (k) { Object.assign(S, { lat: 50, fieldX: 1, logM: 7, tau: 1, kr: 0, polarity: 1, invert: false }, EXPS[k][1]); hist.length = 0; }
  S.exp = k; for (const b of exps.children) b.classList.toggle('on', b.dataset.k === k);
  $('#capT').innerHTML = k ? EXPS[k][2] : 'Your own settings. Watch the decoder dial to see whether the compass still works.';
  $('#chip').textContent = k && EXPS[k][3] ? 'MODEL = BIRD' : 'MODEL'; $('#chip').classList.toggle('real', !!(k && EXPS[k][3]));
  syncAll();
}
$('#boost').onclick = (e) => { S.boost = !S.boost; e.target.classList.toggle('on', S.boost); e.target.textContent = S.boost ? 'BOOSTED' : 'TRUE CONTRAST'; };
$('#scan').onclick = (e) => { S.scan = !S.scan; e.target.textContent = S.scan ? 'SCAN ❚❚' : 'SCAN ▶'; };
for (const b of document.querySelectorAll('[data-rule]')) b.onclick = () => { S.rule = b.dataset.rule; for (const o of document.querySelectorAll('[data-rule]')) o.classList.toggle('on', o === b); resetFlight(); };
$('#retrain').onclick = () => { net = new MLP([N, 48, 24, 3], mulberry32(Date.now() & 65535)); S.training = 1500; hist.length = 0; };

const SRC = [
  ['Xu 2021 · robin Cry4a is magnetically sensitive', 'https://doi.org/10.1038/s41586-021-03618-9'],
  ['Ritz 2000 · the radical-pair compass and its visual pattern', 'https://doi.org/10.1016/S0006-3495(00)76629-X'],
  ['Hiscock 2016 · spin dynamics, hyperfine tensors', 'https://doi.org/10.1073/pnas.1600341113'],
  ['Smith 2022 · tensor table used here', 'https://arxiv.org/abs/2206.07355'],
  ['Wiltschko 1972 · inclination compass', 'https://doi.org/10.1126/science.176.4030.62'],
  ['Wiltschko 2002 · narrow intensity window', 'https://doi.org/10.1007/s00114-002-0356-5'],
  ['Wiltschko 1992 · crossing the magnetic equator', 'https://doi.org/10.1111/j.1439-0310.1992.tb00851.x'],
  ['Code', 'https://github.com/Arnie016/deep-cell/tree/main/compass'],
];
$('#pop').innerHTML = `<h4>WHAT IS COMPUTED</h4>
<span class="r">Spin physics:</span> the full quantum state of two electrons and four nuclei (216 levels) in cryptochrome's FAD–tryptophan radical pair, solved for every field direction. Blue light makes the pair; the field decides how much ends as "signal".<br>
<span class="m">Assumed:</span> molecules line up with each receptor (nobody has measured this), 4 of about 22 nuclei, no electron–electron coupling, one decay rate. The decoder is a 3-layer network trained on simulated views. That birds perceive this as vision is a hypothesis.
<h4>SOURCES</h4><div class="chips">${SRC.map(([t, u]) => `<a target="_blank" rel="noopener" href="${u}">${t}</a>`).join('')}</div>`;
$('#more').onclick = () => $('#pop').classList.toggle('on');
document.addEventListener('pointerdown', (e) => { if (!e.target.closest('#pop,#more')) $('#pop').classList.remove('on'); });

// ---- eye view ----------------------------------------------------------------------------------------------------
const eye = $('#eye'), ectx = eye.getContext('2d'), RES = 200, off = Object.assign(document.createElement('canvas'), { width: RES, height: RES }), octx = off.getContext('2d'), img = octx.createImageData(RES, RES);
let eyeSize = 400;
function fit() { const st = $('#stage').getBoundingClientRect(); eyeSize = Math.max(220, Math.floor(Math.min(st.width - 24, (innerWidth > 900 ? st.height : innerWidth) - 66))); const dpr = Math.min(2, devicePixelRatio || 1); eye.width = eye.height = eyeSize * dpr; eye.style.width = eye.style.height = eyeSize + 'px'; }
addEventListener('resize', fit); fit();
let drag = null;
eye.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, psi: S.psi }; eye.setPointerCapture(e.pointerId); });
eye.addEventListener('pointermove', (e) => { if (drag) { S.psi = drag.psi + (e.clientX - drag.x) / eyeSize * Math.PI; } });
eye.addEventListener('pointerup', () => { drag = null; });
const proj = (d) => { const th = Math.acos(clamp(d[0], -1, 1)), s = Math.sin(th) || 1, r = th / (Math.PI / 2); return [-d[1] / s * r, -d[2] / s * r]; };   // head direction -> unit disc

function drawEye(b, cmin, cmax, t) {
  const D = img.data, mean = (cmin + cmax) / 2; let p = 0;
  for (let j = 0; j < RES; j++) for (let i = 0; i < RES; i++, p += 4) {
    const u = (i + 0.5) / RES * 2 - 1, v = (j + 0.5) / RES * 2 - 1, r = Math.hypot(u, v);
    if (r > 1) { D[p + 3] = 0; continue; }
    const th = r * Math.PI / 2, sn = r > 1e-6 ? Math.sin(th) / r : 0, dx = Math.cos(th), dy = -u * sn, dz = -v * sn;
    let cr, cg, cb;
    if (dz > 0) { const k = 1 - dz; cr = 10 + 26 * k; cg = 18 + 40 * k; cb = 40 + 62 * k; } else { const k = 1 + dz; cr = 8 + 10 * k; cg = 13 + 12 * k; cb = 12 + 10 * k; }
    const c = Math.abs(dx * b[0] + dy * b[1] + dz * b[2]), xx = Math.acos(Math.min(1, c)) / (Math.PI / 2) * (NTH - 1), k0 = Math.min(NTH - 2, Math.floor(xx)), s = curve[k0] + (curve[k0 + 1] - curve[k0]) * (xx - k0);
    if (S.boost) { const q = cmax > cmin ? (s - cmin) / (cmax - cmin) : 0.5, g = 0.45 + 1.25 * q; cr = cr * g + 70 * q * q; cg = cg * g + 46 * q * q; cb = cb * g; }
    else { const g = s / mean; cr *= g; cg *= g; cb *= g; }
    D[p] = cr; D[p + 1] = cg; D[p + 2] = cb; D[p + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  const W = eye.width, c = ectx, h = W / 2; c.clearRect(0, 0, W, W); c.imageSmoothingEnabled = true; c.drawImage(off, 0, 0, W, W);
  c.save(); c.translate(h, h);
  // horizon and compass marks
  c.strokeStyle = 'rgba(233,238,242,.35)'; c.lineWidth = W / 600; c.beginPath(); c.moveTo(-h, 0); c.lineTo(h, 0); c.stroke();
  c.font = `600 ${W / 34}px ui-monospace,Menlo,monospace`; c.textAlign = 'center'; c.fillStyle = 'rgba(233,238,242,.85)';
  for (let a = 0; a < 360; a += 15) { const rel = S.psi - a * deg, d = [Math.cos(rel), Math.sin(rel), 0]; if (d[0] <= 0.02) continue; const [u] = proj(d), major = a % 90 === 0;
    c.beginPath(); c.moveTo(u * h, 0); c.lineTo(u * h, -(major ? W / 40 : W / 90)); c.stroke(); if (major) c.fillText('NESW'[a / 90], u * h, -W / 28); }
  // receptors: what each one reports (noisy, mean removed)
  for (let i = 0; i < N; i++) { const [u, v] = proj([rec[3 * i], rec[3 * i + 1], rec[3 * i + 2]]), q = clamp(x[i] / 1.4, -1, 1);
    c.fillStyle = q > 0 ? `rgba(255,${190 - 40 * q | 0},${110 - 60 * q | 0},${0.25 + 0.7 * q})` : `rgba(${120 + 60 * q | 0},${190 + 20 * q | 0},255,${0.25 - 0.7 * q})`;
    c.beginPath(); c.arc(u * h * 0.985, v * h * 0.985, W / 190, 0, 7); c.fill(); }
  // where the field line pierces the view
  const e = b[0] >= 0 ? b : b.map(v => -v), [fu, fv] = proj(e); c.strokeStyle = 'rgba(127,224,196,.95)'; c.lineWidth = W / 380;
  c.beginPath(); c.arc(fu * h, fv * h, W / 60, 0, 7); c.moveTo(fu * h - W / 36, fv * h); c.lineTo(fu * h + W / 36, fv * h); c.moveTo(fu * h, fv * h - W / 36); c.lineTo(fu * h, fv * h + W / 36); c.stroke();
  c.fillStyle = 'rgba(127,224,196,.95)'; c.font = `600 ${W / 46}px ui-monospace,Menlo,monospace`; c.textAlign = 'left'; c.fillText('field line', fu * h + W / 30, fv * h - W / 60);
  c.restore();
}

// ---- molecule: singlet yield over field directions ---------------------------------------------------------------
const mol = $('#mol'), mctx = mol.getContext('2d'), MR = 150, moff = Object.assign(document.createElement('canvas'), { width: MR, height: MR }), moctx = moff.getContext('2d'), mimg = moctx.createImageData(MR, MR);
const ramp = (q) => { q = clamp(q, 0, 1); return [20 + 235 * Math.pow(q, 1.3), 40 + 170 * q, 110 + 60 * Math.sin(q * 3.1) - 90 * q * q]; };
function drawMol(t, B, tau) {
  const m = table.map(Math.round(clamp(B, 0, 150)), tau), nT = table.nT, nP = table.nP; let lo = 9, hi = -9;
  for (const row of m) for (const v of row) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const ay = t * 0.25, tilt = 0.5, ca = Math.cos(ay), sa = Math.sin(ay), ct = Math.cos(tilt), st = Math.sin(tilt), D = mimg.data; let p = 0;
  for (let j = 0; j < MR; j++) for (let i = 0; i < MR; i++, p += 4) {
    const u = (i + 0.5) / MR * 2 - 1, v = 1 - (j + 0.5) / MR * 2, r2 = u * u + v * v; if (r2 > 1) { D[p + 3] = 0; continue; }
    const w = Math.sqrt(1 - r2);                         // screen: u right, v up, w toward viewer
    const y1 = v * ct + w * st, z1 = -v * st + w * ct;   // tilt
    let mx = u * ca + z1 * sa, mz = y1, my = -u * sa + z1 * ca;   // molecular frame: z (flavin normal) is screen-up
    if (mz < 0) { mx = -mx; my = -my; mz = -mz; }
    const th = Math.acos(Math.min(1, mz)) / (Math.PI / 2) * (nT - 1), it = Math.min(nT - 2, Math.floor(th)), ft = th - it;
    let ph = Math.atan2(my, mx); if (ph < 0) ph += 2 * Math.PI; const pp = ph / (2 * Math.PI) * nP, ip = Math.floor(pp) % nP, fp = pp - Math.floor(pp), ip2 = (ip + 1) % nP;
    const val = (m[it][ip] * (1 - fp) + m[it][ip2] * fp) * (1 - ft) + (m[it + 1][ip] * (1 - fp) + m[it + 1][ip2] * fp) * ft;
    const [cr, cg, cb] = ramp(hi > lo ? (val - lo) / (hi - lo) : 0.5), sh = 0.55 + 0.45 * w;
    D[p] = cr * sh; D[p + 1] = cg * sh; D[p + 2] = cb * sh; D[p + 3] = 255;
  }
  moctx.putImageData(mimg, 0, 0);
  const W = mol.width, H = mol.height, c = mctx, s = H * 0.82; c.clearRect(0, 0, W, H); c.drawImage(moff, W * 0.36 - s / 2, H / 2 - s / 2, s, s);
  c.strokeStyle = 'rgba(233,238,242,.6)'; c.lineWidth = 2; c.beginPath(); c.moveTo(W * 0.36, H / 2 - s / 2 * Math.cos(tilt) - 4); c.lineTo(W * 0.36, 8); c.stroke();
  c.fillStyle = 'rgba(233,238,242,.75)'; c.font = '600 29px ui-monospace,Menlo,monospace'; c.textAlign = 'left'; c.fillText('flavin normal', W * 0.36 + 10, 24);
  const gx = W * 0.74, gw = 22, gh = H * 0.62, gy = H * 0.2; for (let k = 0; k < gh; k++) { const [cr, cg, cb] = ramp(1 - k / gh); c.fillStyle = `rgb(${cr | 0},${cg | 0},${cb | 0})`; c.fillRect(gx, gy + k, gw, 1.5); }
  c.fillStyle = '#e9eef2'; c.font = '600 31px ui-monospace,Menlo,monospace'; c.fillText(hi.toFixed(3), gx + gw + 10, gy + 12); c.fillText(lo.toFixed(3), gx + gw + 10, gy + gh);
  c.fillStyle = 'rgba(143,163,179,1)'; c.font = '600 23px ui-monospace,Menlo,monospace'; c.fillText('singlet', gx + gw + 10, gy + gh / 2 - 4); c.fillText('yield', gx + gw + 10, gy + gh / 2 + 16);
  $('#molT').textContent = `${((hi - lo) * 100).toFixed(1)}% swing`;
}

// ---- decoder dial ------------------------------------------------------------------------------------------------
const dial = $('#dial'), dctx = dial.getContext('2d');
function drawDial(est, tr) {
  const W = dial.width, H = dial.height, c = dctx, cx = W / 2, cy = H / 2 - 8, r = H * 0.34; c.clearRect(0, 0, W, H);
  c.strokeStyle = 'rgba(160,190,210,.3)'; c.lineWidth = 2; c.beginPath(); c.arc(cx, cy, r, 0, 7); c.stroke();
  c.fillStyle = 'rgba(143,163,179,1)'; c.font = '600 25px ui-monospace,Menlo,monospace'; c.textAlign = 'center'; c.fillText('BEAK', cx, cy - r - 12);
  const pt = (a, rr) => [cx - Math.sin(a) * rr, cy - Math.cos(a) * rr];          // bearing a = to the left of the beak
  { const nb = S.polarity === -1 ? S.psi + Math.PI : S.psi, [nx, ny] = pt(nb, r + 22); c.fillStyle = '#e9eef2'; c.font = '700 26px ui-monospace,Menlo,monospace'; c.fillText('N', nx, ny + 9); }
  for (const h of hist) { const [px, py] = pt(h.b, r); c.fillStyle = 'rgba(255,179,92,.35)'; c.beginPath(); c.arc(px, py, 5, 0, 7); c.fill(); }
  let [tx, ty] = pt(tr, r * 1.02); c.strokeStyle = 'rgba(127,224,196,.9)'; c.lineWidth = 3; c.setLineDash([8, 7]); c.beginPath(); c.moveTo(cx, cy); c.lineTo(tx, ty); c.stroke(); c.setLineDash([]);
  [tx, ty] = pt(est.bearing, r * clamp(est.conf, 0.05, 1.05)); c.strokeStyle = '#ffb35c'; c.lineWidth = 7; c.lineCap = 'round'; c.beginPath(); c.moveTo(cx, cy); c.lineTo(tx, ty); c.stroke();
  c.fillStyle = '#ffb35c'; c.beginPath(); c.arc(cx, cy, 8, 0, 7); c.fill();
  c.textAlign = 'left'; c.font = '600 25px ui-monospace,Menlo,monospace'; c.fillStyle = 'rgba(127,224,196,.95)'; c.fillText('– – true dip end', 12, H - 40); c.fillStyle = '#ffb35c'; c.fillText('—— decoded', 12, H - 12);
  c.textAlign = 'right'; c.fillStyle = 'rgba(143,163,179,1)'; c.fillText(`dip ${(est.inc / deg).toFixed(0)}° (true ${Math.abs(field().inc / deg).toFixed(0)}°)`, W - 12, H - 12);
  if (hist.length > 8) { const e = hist.map(h => Math.abs(h.e)).sort((a, b) => a - b)[hist.length >> 1]; $('#dialT').textContent = S.training > 0 ? `training… ${S.training}` : `error ${(e / deg).toFixed(e / deg < 10 ? 1 : 0)}° · conf ${est.conf.toFixed(2)}`; }
}

// ---- flight map --------------------------------------------------------------------------------------------------
const map = $('#map'), fctx = map.getContext('2d'), frng = mulberry32(5), fx = new Float64Array(N), fcurve = new Float64Array(NTH);
let birds = [], flightWait = 0;
function resetFlight() { birds = Array.from({ length: 6 }, () => ({ st: flightInit(), path: [] })); flightWait = 0; }
resetFlight();
function stepFlight() {
  let all = true;
  for (const b of birds) { for (let k = 0; k < 3; k++) flightStep(b.st, S.rule, net, table, rec, frng, fx, fcurve); b.path.push([b.st.lat, b.st.lon]); if (!b.st.done) all = false; }
  if (all && ++flightWait > 150) resetFlight();
  const W = map.width, H = map.height, c = fctx, Y = (lat) => H * (0.06 + 0.88 * (58 - lat) / 104), X = (lon) => W / 2 + lon * W / 70; c.clearRect(0, 0, W, H);
  c.font = '600 23px ui-monospace,Menlo,monospace'; c.textAlign = 'left';
  for (let lat = 45; lat >= -45; lat -= 15) { const eq = lat === 0; c.strokeStyle = eq ? 'rgba(255,179,92,.8)' : 'rgba(160,190,210,.18)'; c.lineWidth = eq ? 2.5 : 1; c.beginPath(); c.moveTo(0, Y(lat)); c.lineTo(W, Y(lat)); c.stroke();
    c.fillStyle = eq ? '#ffb35c' : 'rgba(143,163,179,.9)'; c.fillText(eq ? 'magnetic equator · field flat' : `${Math.abs(lat)}°${lat > 0 ? 'N' : 'S'} · dip ${Math.abs(dipole(lat).inc / deg).toFixed(0)}°`, 8, Y(lat) - 6); }
  for (const b of birds) { c.strokeStyle = 'rgba(127,224,196,.75)'; c.lineWidth = 2; c.beginPath(); b.path.forEach(([la, lo], i) => i ? c.lineTo(X(lo), Y(la)) : c.moveTo(X(lo), Y(la))); c.stroke();
    c.fillStyle = '#e9eef2'; c.beginPath(); c.arc(X(b.st.lon), Y(b.st.lat), 5, 0, 7); c.fill(); }
  const lats = birds.map(b => b.st.lat); $('#mapT').textContent = `now ${Math.abs(lats[0]).toFixed(0)}°${lats[0] >= 0 ? 'N' : 'S'}`;
}

// ---- loop --------------------------------------------------------------------------------------------------------
let last = performance.now(), frame = 0, lastEst = { bearing: 0, conf: 0, inc: 0 };
function tick(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now; frame++; const t = now / 1000;
  if (S.scan && !drag) S.psi += dt * 0.22;
  if (S.training > 0) { trainSteps(net, DEFAULT, table, rec, rng, 12, 64, 2e-3); S.training -= 12; if (S.training <= 0) { hist.length = 0; resetFlight(); } }
  const { poleward, f } = truth(); table.curve(f.B, S.tau, S.kr, curve);
  let cmin = 9, cmax = -9; for (const v of curve) { if (v < cmin) cmin = v; if (v > cmax) cmax = v; }
  const b = fieldDir(S.psi, f.inc, { polarity: S.polarity, invertVertical: S.invert });
  sense(rec, b, curve, Math.pow(10, S.logM), rng, x);
  lastEst = decode(net, x); hist.push({ b: lastEst.bearing, e: angDiff(lastEst.bearing, poleward) }); if (hist.length > 90) hist.shift();
  drawEye(b, cmin, cmax, t); drawDial(lastEst, poleward);
  if (frame % 2 === 0) drawMol(t, f.B, S.tau);
  if (frame % 2 === 1) stepFlight();
  SIM.contrast = cmax - cmin;
  requestAnimationFrame(tick);
}
window.SIM = { ready: true, S, release() {}, go() {}, set: (o) => { Object.assign(S, o); hist.length = 0; syncAll(); }, exp: setExp,
  state: () => ({ ...S, est: lastEst, medErr: hist.length ? hist.map(h => Math.abs(h.e)).sort((a, b) => a - b)[hist.length >> 1] / deg : null, contrast: SIM.contrast, birds: birds.map(b => +b.st.lat.toFixed(1)) }) };
setExp('normal'); requestAnimationFrame(tick);
