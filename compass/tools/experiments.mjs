// Trains the decoder and runs the experiments. node tools/experiments.mjs  ->  data/decoder.json, data/results.json
import fs from 'node:fs';
import { YieldTable, MLP, DEFAULT, receptors, fieldDir, sense, decode, angDiff, trainSteps, mulberry32, NTH, dipole, flightInit, flightStep } from '../js/compass.js';
const here = new URL('..', import.meta.url).pathname;
const table = new YieldTable(JSON.parse(fs.readFileSync(here + 'data/yield.json')));
const rec = receptors(DEFAULT.n), deg = Math.PI / 180, n = DEFAULT.n;
const med = a => { const s = [...a].sort((p, q) => p - q); return s[s.length >> 1]; };

// median absolute bearing error (degrees) over random headings; `expect` maps true heading -> expected decoded bearing
function evalNet(net, o = {}) {
  const rng = mulberry32(o.seed || 99), x = new Float64Array(n), curve = table.curve(o.B ?? 50, o.tau ?? 1, o.kr ?? 0), errs = [], confs = [], incErr = [], raw = [];
  for (let i = 0; i < (o.trials || 1500); i++) {
    const psi = rng() * 2 * Math.PI, inc = (o.inc ?? (25 + 60 * rng())) * deg;
    sense(rec, fieldDir(psi, inc, o.field || {}), curve, o.M ?? 1e7, rng, x);
    const d = decode(net, x), want = psi + (o.shift || 0);
    errs.push(Math.abs(angDiff(d.bearing, want)) / deg); confs.push(d.conf); incErr.push(Math.abs(d.inc - inc) / deg); raw.push(angDiff(d.bearing, psi) / deg);
  }
  return { medianErr: +med(errs).toFixed(2), within30: +(errs.filter(e => e < 30).length / errs.length).toFixed(3), conf: +med(confs).toFixed(3), incErr: +med(incErr).toFixed(2), raw };
}
const strip = r => { const { raw, ...rest } = r; return rest; };

const t0 = Date.now(), R = { config: DEFAULT };
let net = new MLP([n, 48, 24, 3], mulberry32(3)); let curveLog = [];
const reuse = process.argv.includes('--reuse') && fs.existsSync(here + 'data/decoder.json');
if (reuse) { net = MLP.fromJSON(JSON.parse(fs.readFileSync(here + 'data/decoder.json'))); curveLog = JSON.parse(fs.readFileSync(here + 'data/results.json')).training.loss; }
else trainSteps(net, DEFAULT, table, rec, mulberry32(11), 6000, 96, 2e-3, (s, l) => { if (s % 250 === 0) { curveLog.push([s, +l.toFixed(4)]); } });
R.training = { steps: 6000, batch: 96, loss: curveLog };
console.log('trained', ((Date.now() - t0) / 1000).toFixed(0) + ' s', 'final loss', curveLog.at(-1));

R.baseline = strip(evalNet(net));
R.noise = [3, 4, 5, 6, 7, 8, 9].map(e => ({ events: 10 ** e, ...strip(evalNet(net, { M: 10 ** e })) }));
R.polarityFlip = strip(evalNet(net, { field: { polarity: -1 } }));
R.verticalInverted = { vsTrue: strip(evalNet(net, { field: { invertVertical: true } })), vsOpposite: strip(evalNet(net, { field: { invertVertical: true }, shift: Math.PI })) };
{ const r = evalNet(net, { inc: 0 }); const near = r.raw.filter(v => Math.abs(v) < 45).length, far = r.raw.filter(v => Math.abs(v) > 135).length;
  R.horizontalField = { ...strip(r), fracNearTrue: +(near / r.raw.length).toFixed(3), fracNearOpposite: +(far / r.raw.length).toFixed(3) }; }
R.inclination = [0, 5, 10, 20, 40, 60, 80, 88].map(i => ({ inc: i, ...strip(evalNet(net, { inc: i })) }));
R.fieldStrength = [5, 10, 15, 25, 35, 50, 65, 100, 150].map(B => ({ B, ...strip(evalNet(net, { B })) }));
R.fineTune = [10, 150].map(B => { const m = net.clone(), cfg = { ...DEFAULT, B: [B, B] }, rng = mulberry32(5), out = [{ steps: 0, ...strip(evalNet(m, { B })) }]; let done = 0;
  for (const s of [25, 100, 400, 1500]) { trainSteps(m, cfg, table, rec, rng, s - done, 96, 1e-3); done = s; out.push({ steps: s, ...strip(evalNet(m, { B })) }); }
  return { B, curve: out, backAt50: strip(evalNet(m, { B: 50 })) }; });
R.lifetime = table.tau.map(tau => { const c = table.curve(50, tau, 0); return { tau, contrast: +(Math.max(...c) - Math.min(...c)).toFixed(5), ...strip(evalNet(net, { tau })) }; });
R.relaxation = [0, 0.5, 1, 2, 4, 9].map(kr => { const c = table.curve(50, 1, kr); return { kr, contrast: +(Math.max(...c) - Math.min(...c)).toFixed(5), ...strip(evalNet(net, { kr })) }; });
R.earth = [0, 10, 20, 35, 50, 65, 80].map(lat => { const d = dipole(lat); return { lat, inc: +(d.inc / deg).toFixed(1), B: +d.B.toFixed(1), ...strip(evalNet(net, { inc: d.inc / deg, B: d.B })) }; });

// Flight test (see flightStep in compass.js)
function fly(rule, seed) { const rng = mulberry32(seed), x = new Float64Array(n), curve = new Float64Array(NTH), st = flightInit(), path = [];
  while (!st.done) { flightStep(st, rule, net, table, rec, rng, x, curve); if (st.steps % 5 === 0) path.push([+st.lat.toFixed(2), +st.lon.toFixed(2)]); }
  return { final: st.lat, path }; }
R.equator = {}; for (const rule of ['fixed', 'switch']) { const runs = Array.from({ length: 40 }, (_, i) => fly(rule, 100 + i));
  R.equator[rule] = { medianFinalLat: +med(runs.map(r => r.final)).toFixed(1), minFinal: +Math.min(...runs.map(r => r.final)).toFixed(1), maxFinal: +Math.max(...runs.map(r => r.final)).toFixed(1), sample: runs[0].path }; }
console.log('equator', JSON.stringify({ fixed: { ...R.equator.fixed, sample: undefined }, sw: { ...R.equator.switch, sample: undefined } }));

fs.writeFileSync(here + 'data/decoder.json', JSON.stringify(net.toJSON()));
fs.writeFileSync(here + 'data/results.json', JSON.stringify(R, null, 1));
console.log(JSON.stringify({ baseline: R.baseline, polarityFlip: R.polarityFlip, verticalInverted: R.verticalInverted, horizontalField: R.horizontalField }, null, 1));
for (const k of ['noise', 'inclination', 'fieldStrength', 'lifetime', 'relaxation', 'earth']) console.log(k, R[k].map(r => Object.values(r).slice(0, 2).concat(r.medianErr).join('/')).join('  '));
console.log('fineTune', JSON.stringify(R.fineTune.map(f => ({ B: f.B, c: f.curve.map(c => c.steps + ':' + c.medianErr), back: f.backAt50.medianErr }))));
console.log('total', ((Date.now() - t0) / 1000).toFixed(0) + ' s');
