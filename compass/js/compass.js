// Bird compass engine: yield table -> retina pattern -> learned decoder. Runs in the browser and in node.
// Head frame: x = beak, y = left, z = up. Angles in radians. Heading psi = clockwise from magnetic north.

export const SCALE = 0.004;            // contrast unit for the decoder input (yield units)
export const NTH = 91;                 // samples of the pattern curve over 0..90 degrees

export function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
export function gauss(r) { let u = 0; while (u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
const lerp = (a, b, t) => a + (b - a) * t;

export class YieldTable {
  constructor(j) { Object.assign(this, { B: j.B_uT, tau: j.tau_us, nT: j.nTheta, nP: j.nPhi, ring: j.ring, mapB: j.mapB, mapTau: j.mapTau }); this.lt = this.tau.map(Math.log); }
  _ix(arr, v) { const n = arr.length; if (v <= arr[0]) return [0, 0]; if (v >= arr[n - 1]) return [n - 2, 1]; let i = 0; while (arr[i + 1] < v) i++; return [i, (v - arr[i]) / (arr[i + 1] - arr[i])]; }
  // singlet yield, averaged about the flavin normal; thetaFrac = theta / 90deg in 0..1
  phi(B, tau, thetaFrac) {
    const x = Math.min(1, Math.max(0, thetaFrac)) * (this.nT - 1), k = Math.min(this.nT - 2, Math.floor(x)), fk = x - k;
    const [ib, fb] = this._ix(this.B, B), [it, ft] = this._ix(this.lt, Math.log(tau)); let s = 0;
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) { const r = this.ring[ib + a][it + b]; s += (a ? fb : 1 - fb) * (b ? ft : 1 - ft) * (r[k] * (1 - fk) + r[k + 1] * fk); }
    return s;
  }
  // with random spin relaxation at rate kr (per microsecond): relaxed pairs are 1/4 singlet
  phiRelax(B, tau, kr, thetaFrac) { const k = 1 / tau, ke = k + kr; return k / ke * this.phi(B, 1 / ke, thetaFrac) + 0.25 * kr / ke; }
  // signalling fraction (1 - singlet yield) sampled over theta = 0..90 deg
  curve(B, tau, kr = 0, out = new Float64Array(NTH)) { for (let i = 0; i < NTH; i++) out[i] = 1 - this.phiRelax(B, tau, kr, i / (NTH - 1)); return out; }
  // full direction map (no averaging) nearest to the given condition: rows theta 0..90, cols phi
  map(B, tau) { if (Math.abs(tau - 1) < 1e-6 || B !== 50) { const [i, f] = this._ix(this.B, B); return this.mapB[f > 0.5 ? i + 1 : i]; } const [i, f] = this._ix(this.lt, Math.log(tau)); return this.mapTau[f > 0.5 ? i + 1 : i]; }
}

// receptors spread evenly over the forward hemisphere
export function receptors(n) {
  const d = new Float64Array(n * 3), g = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) { const x = (i + 0.5) / n, r = Math.sqrt(1 - x * x), a = i * g; d[3 * i] = x; d[3 * i + 1] = r * Math.cos(a); d[3 * i + 2] = r * Math.sin(a); }
  return d;
}

// unit field vector in the head frame. inc > 0 dips below the horizon (northern hemisphere).
export function fieldDir(psi, inc, o = {}) {
  let b = [Math.cos(inc) * Math.cos(psi), Math.cos(inc) * Math.sin(psi), -Math.sin(inc) * (o.invertVertical ? -1 : 1)];
  if (o.polarity === -1) b = b.map(v => -v);
  if (o.pitch) { const c = Math.cos(o.pitch), s = Math.sin(o.pitch); b = [c * b[0] + s * b[2], b[1], -s * b[0] + c * b[2]]; }
  if (o.roll) { const c = Math.cos(o.roll), s = Math.sin(o.roll); b = [b[0], c * b[1] - s * b[2], s * b[1] + c * b[2]]; }
  return b;
}

// what the receptors report: mean-subtracted signalling fraction with shot noise from M radical-pair events each
export function sense(rec, b, curve, M, rng, out) {
  const n = rec.length / 3; let mean = 0;
  for (let i = 0; i < n; i++) {
    const c = Math.abs(rec[3 * i] * b[0] + rec[3 * i + 1] * b[1] + rec[3 * i + 2] * b[2]);
    const x = Math.acos(Math.min(1, c)) / (Math.PI / 2) * (NTH - 1), k = Math.min(NTH - 2, Math.floor(x));
    let s = curve[k] + (curve[k + 1] - curve[k]) * (x - k);
    if (M > 0 && rng) s += gauss(rng) * Math.sqrt(s * (1 - s) / M);
    out[i] = s; mean += s;
  }
  mean /= n; for (let i = 0; i < n; i++) out[i] = (out[i] - mean) / SCALE;
  return out;
}

export class MLP {
  constructor(sizes, rng = mulberry32(7)) {
    this.sizes = sizes; this.W = []; this.b = []; this.t = 0;
    for (let l = 0; l < sizes.length - 1; l++) { const w = new Float64Array(sizes[l] * sizes[l + 1]), s = Math.sqrt(2 / (sizes[l] + sizes[l + 1])); for (let i = 0; i < w.length; i++) w[i] = gauss(rng) * s; this.W.push(w); this.b.push(new Float64Array(sizes[l + 1])); }
    this._alloc();
  }
  _alloc() {
    const z = a => new Float64Array(a.length);
    this.a = this.sizes.map(n => new Float64Array(n)); this.d = this.sizes.map(n => new Float64Array(n));
    this.gW = this.W.map(z); this.gb = this.b.map(z); this.mW = this.W.map(z); this.vW = this.W.map(z); this.mb = this.b.map(z); this.vb = this.b.map(z);
  }
  forward(x) {
    const L = this.W.length; this.a[0].set(x);
    for (let l = 0; l < L; l++) { const ni = this.sizes[l], no = this.sizes[l + 1], w = this.W[l], ai = this.a[l], ao = this.a[l + 1], last = l === L - 1;
      for (let o = 0; o < no; o++) { let s = this.b[l][o]; const off = o * ni; for (let i = 0; i < ni; i++) s += w[off + i] * ai[i]; ao[o] = last ? s : Math.tanh(s); } }
    return this.a[L];
  }
  // one Adam step on a batch; X is bs*nIn, Y is bs*nOut. Returns mean squared error.
  train(X, Y, bs, lr = 2e-3) {
    const L = this.W.length, nIn = this.sizes[0], nOut = this.sizes[L]; let loss = 0;
    for (const g of this.gW) g.fill(0); for (const g of this.gb) g.fill(0);
    for (let s = 0; s < bs; s++) {
      const out = this.forward(X.subarray(s * nIn, (s + 1) * nIn)), dl = this.d[L];
      for (let o = 0; o < nOut; o++) { const e = out[o] - Y[s * nOut + o]; loss += e * e; dl[o] = 2 * e / nOut; }
      for (let l = L - 1; l >= 0; l--) { const ni = this.sizes[l], no = this.sizes[l + 1], w = this.W[l], ai = this.a[l], dn = this.d[l + 1], dp = this.d[l], gw = this.gW[l], gb = this.gb[l];
        dp.fill(0);
        for (let o = 0; o < no; o++) { const g = dn[o]; if (g === 0) continue; gb[o] += g; const off = o * ni; for (let i = 0; i < ni; i++) { gw[off + i] += g * ai[i]; dp[i] += g * w[off + i]; } }
        if (l > 0) for (let i = 0; i < ni; i++) dp[i] *= 1 - ai[i] * ai[i]; }
    }
    this.t++; const b1 = 0.9, b2 = 0.999, c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    const step = (p, g, m, v) => { for (let i = 0; i < p.length; i++) { const gi = g[i] / bs; m[i] = b1 * m[i] + (1 - b1) * gi; v[i] = b2 * v[i] + (1 - b2) * gi * gi; p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8); } };
    for (let l = 0; l < L; l++) { step(this.W[l], this.gW[l], this.mW[l], this.vW[l]); step(this.b[l], this.gb[l], this.mb[l], this.vb[l]); }
    return loss / (bs * nOut);
  }
  toJSON() { const r = a => Array.from(a, v => +v.toFixed(5)); return { sizes: this.sizes, W: this.W.map(r), b: this.b.map(r) }; }
  static fromJSON(j) { const m = new MLP(j.sizes); m.W = j.W.map(a => Float64Array.from(a)); m.b = j.b.map(a => Float64Array.from(a)); m._alloc(); return m; }
  clone() { return MLP.fromJSON(this.toJSON()); }
}

export const DEFAULT = { n: 192, tau: 1, kr: 0, B: [45, 55], inc: [25, 85], logM: [5, 8], jitter: 6 };   // degrees, microtesla, microseconds

// fill one training example: receptor inputs and the target (cos, sin of the poleward bearing; |inclination| / 90deg)
export function example(cfg, table, rec, rng, x, y, curve) {
  const psi = rng() * 2 * Math.PI, inc = lerp(cfg.inc[0], cfg.inc[1], rng()) * Math.PI / 180, B = lerp(cfg.B[0], cfg.B[1], rng());
  const M = Math.pow(10, lerp(cfg.logM[0], cfg.logM[1], rng())), j = cfg.jitter * Math.PI / 180;
  table.curve(B, cfg.tau, cfg.kr, curve);
  sense(rec, fieldDir(psi, inc, { pitch: gauss(rng) * j, roll: gauss(rng) * j }), curve, M, rng, x);
  y[0] = Math.cos(psi); y[1] = Math.sin(psi); y[2] = inc / (Math.PI / 2);
}

export function trainSteps(net, cfg, table, rec, rng, steps, bs = 96, lr = 2e-3, onStep) {
  const n = rec.length / 3, X = new Float64Array(bs * n), Y = new Float64Array(bs * 3), curve = new Float64Array(NTH); let loss = 0;
  for (let s = 0; s < steps; s++) {
    for (let k = 0; k < bs; k++) example(cfg, table, rec, rng, X.subarray(k * n, (k + 1) * n), Y.subarray(k * 3, (k + 1) * 3), curve);
    loss = net.train(X, Y, bs, lr); if (onStep) onStep(s, loss);
  }
  return loss;
}

// decoded poleward bearing (radians, to the left of the beak), confidence (vector length) and |inclination| (radians)
export function decode(net, x) { const o = net.forward(x); return { bearing: Math.atan2(o[1], o[0]), conf: Math.hypot(o[0], o[1]), inc: o[2] * Math.PI / 2 }; }
export const angDiff = (a, b) => { let d = (a - b) % (2 * Math.PI); if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI; return d; };

// Earth as a centred dipole: inclination and strength at a magnetic latitude (degrees). B0 = equatorial field.
export const B0_UT = 29.4;
export function dipole(latDeg) { const l = latDeg * Math.PI / 180; return { inc: Math.atan(2 * Math.tan(l)), B: B0_UT * Math.sqrt(1 + 3 * Math.sin(l) ** 2) }; }

// Flight test shared by the page and the experiment runner. 25 km per step from 50 N, flying "equatorward".
// rule 'fixed': never changes. rule 'switch': once the field reads horizontal, hold course 1,000 km, then fly "poleward".
export function flightInit() { return { lat: 50, lon: 0, head: Math.PI, hold: -1, poleward: false, steps: 0, done: false, conf: 1 }; }
export function flightStep(st, rule, net, table, rec, rng, x, curve, M = 1e6) {
  if (st.done) return st;
  const d = dipole(st.lat), deg = Math.PI / 180; table.curve(d.B, 1, 0, curve);
  const psi = st.lat >= 0 ? st.head : st.head - Math.PI;                 // true poleward bearing, to the left of the beak
  sense(rec, fieldDir(psi, Math.abs(d.inc)), curve, M, rng, x);
  const est = decode(net, x); st.conf = est.conf;
  if (rule === 'switch' && st.hold < 0 && !st.poleward && est.conf < 0.5) st.hold = 40;
  if (st.hold > 0) { st.hold--; if (st.hold === 0) st.poleward = true; }
  else if (est.conf > 0.3) st.head -= 0.5 * angDiff(est.bearing, st.poleward ? 0 : Math.PI);
  st.lat += Math.cos(st.head) * 0.225; st.lon += Math.sin(st.head) * 0.225 / Math.max(0.2, Math.cos(st.lat * deg));
  st.steps++; if (st.steps >= 700 || st.lat <= -40 || st.lat >= 85) st.done = true;
  return st;
}
