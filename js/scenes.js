// Mechanism scenes: scripted actors inside the packed crowd. Each scene loops on global time `t` (seconds)
// so any frame is reproducible: scene.update(t) places its actors, scene.labels(t) names them, scene.step(t)
// says which numbered step of the card is happening.
import { clamp, lerp, ss, seg, add3, mix3, dot3, cross3, norm3, dist3, quatRandom, qmul, qaxis, qrot, qFromTo, wob, travel, tumble } from './util.js';

const HIDE = [0, 0, 1e5];
const ATP_B = [[0, 0, 0, 0.5, 0], [0.62, 0.12, 0, 0.36, 1], [1.05, 0.35, 0.1, 0.34, 1], [1.45, 0.62, 0.15, 0.34, 1]];
const ADP_B = ATP_B.slice(0, 3), PI_B = [[0, 0, 0, 0.36, 1]];
const NUC_C = [[0.45, 1.0, 0.55], [1.0, 0.5, 0.2]];

export function buildScenes(c) {
  const { M, mols, addMol, reserve, free, r, special, MT, B, ZLO, ZHI, memAt } = c;   // M[type]: bound_nm, axis…; MT: lattice sites
  const S = {}, pushers = [];
  const put = (i, p, q) => { const m = mols[i]; m.pos = p; if (q) m.qs = q; };
  const bead = (type, hero, rad, col) => addMol(type, HIDE, [0, 0, 0, 1], { beads: [[0, 0, 0, rad, 0]], colors: [col], hero, scr: true, vol: 0, mass: 0, bound: rad + 0.4 });
  const actor = (type, hero, o = {}) => addMol(type, HIDE, [0, 0, 0, 1], { hero, scr: true, ...o });
  const small = (type, beads, hero) => addMol(type, HIDE, [0, 0, 0, 1], { beads, colors: NUC_C, hero, scr: true, vol: 0, mass: 0, bound: 1.6 });
  const inBox = (p, rad) => Math.abs(p[0]) < B / 2 - rad && Math.abs(p[1]) < B / 2 - rad && p[2] > ZLO + rad && p[2] < ZHI - rad;
  const spot = (pref, rad, spread = 10) => {
    for (let k = 0; k < 6000; k++) {
      const s = k ? spread * (1 + k / 500) : 0;
      const p = [pref[0] + (r() - 0.5) * s, pref[1] + (r() - 0.5) * s, pref[2] + (r() - 0.5) * s];
      if (inBox(p, rad) && free(p, rad)) return p;
    }
    return pref;
  };
  const pathAt = (P, a) => { a = clamp(a, 0, P.length - 1.001); const i = Math.floor(a); return mix3(P[i], P[i + 1], a - i); };

  // ───────── walker: kinesin-1, hand over hand (hero 1) ─────────
  // Heads are the real motor domain (PDB 3J8Y) in the pose it was solved in on tubulin; binding sites are consecutive
  // αβ-tubulin dimers of one protofilament of the lattice, 8.14 nm apart.
  {
    const hA = addMol('KIN', HIDE, MT.q, { hero: 1, scr: true }), hB = addMol('KIN', HIDE, MT.q, { hero: 1, scr: true, tint: [1.0, 0.66, 0.5] });
    const stalkB = []; for (let t = 0; t < 46; t += 1.0) stalkB.push([0.8 * Math.sin(t * 0.4), 0, t, 0.9, 0]);
    const stalk = addMol('stalk', HIDE, [0, 0, 0, 1], { hero: 1, scr: true, beads: stalkB, colors: [[1, 0.8, 0.25]], vol: 0, mass: 0 });
    const vR = 21, vesB = [], nV = Math.round(4 * Math.PI * vR * vR / 0.65);
    for (let k = 0; k < nV; k++) { const yy = 1 - (k + 0.5) / nV * 2, rr = Math.sqrt(1 - yy * yy), th = k * 2.39996, v = [Math.cos(th) * rr, yy, Math.sin(th) * rr];
      vesB.push([v[0] * vR, v[1] * vR, v[2] * vR, 0.46, 0], [v[0] * (vR - 4.2), v[1] * (vR - 4.2), v[2] * (vR - 4.2), 0.46, 1]); }
    const ves = addMol('vesicle', HIDE, [0, 0, 0, 1], { hero: 1, scr: true, beads: vesB, colors: [[0.75, 0.9, 0.6], [0.6, 0.78, 0.5]], vol: 4 / 3 * Math.PI * vR ** 3, mass: 0, bound: vR });
    const atp = small('atp', ATP_B, 1), adp = small('adp', ADP_B, 1), pi = small('pi', PI_B, 1);
    const stepT = 1.6, NS = 20, top = MT.top;
    const st = (t) => { const n = Math.floor(t / stepT), f = t / stepT - n, nn = ((n % NS) + NS) % NS, sw = ss(0.28, 0.62, f);
      return { f, sw, n: nn, even: nn % 2 === 0, lift: Math.sin(Math.PI * sw) }; };
    const geo = (t) => { const k = st(t), from = MT.site(k.n), front = MT.site(k.n + 1), land = MT.site(k.n + 2), sd = k.even ? 1 : -1;
      const mov = [lerp(from[0], land[0], k.sw), from[1] + 3.2 * k.lift * sd, from[2] + 4.6 * k.lift]; return { k, front, land, mov, sd, cm: (mov[0] + front[0]) / 2 }; };
    let L = {};
    S.walker = { hero: 1, period: stepT, marks: [0, 0.27 * stepT, 0.62 * stepT],
      center: (t) => [geo(t).cm, MT.y, top + 6],
      update(t) {
        const g = geo(t), { k, front, land, mov } = g;
        put(k.even ? hA : hB, mov, qmul(MT.q, qaxis([0, 0, 1], 0.55 * k.lift * g.sd))); put(k.even ? hB : hA, front, MT.q);
        put(stalk, [g.cm, MT.y, top + 1.5]);
        const vc = [g.cm, MT.y + 1.2 * Math.sin(t * 0.9), top + 1.5 + 46 + vR + 0.8 * Math.sin(t * 1.1)]; put(ves, vc);
        pushers.push([vc[0], vc[1], vc[2], vR + 5]);
        const fp = add3(front, [0, 0, 2.4]), lp = add3(land, [0, 0, 2.4]);
        const pAtp = k.f < 0.27 ? travel(add3(fp, [12, -18, 22]), fp, k.f / 0.25, t, 3.1, 2.5) : HIDE, u = seg(k.f, 0.64, 1);
        const pAdp = k.f > 0.64 ? travel(lp, add3(lp, [10, 16, 20]), u, t, 5.2, 2) : HIDE;
        const pPi = k.f > 0.64 ? travel(fp, add3(fp, [-8, -15, 18]), u, t, 7.7, 2) : HIDE;
        put(atp, pAtp, tumble(1, t)); put(adp, pAdp, tumble(2, t)); put(pi, pPi);
        L = { g, vc, pAtp, pAdp, pPi };
      },
      labels() { const { g, vc, pAtp, pAdp, pPi } = L; const o = [
        { p: g.front, t: 'front head · bound', c: 'KIN' }, { p: g.mov, t: g.k.sw > 0.02 && g.k.sw < 0.98 ? 'rear head · swinging' : 'rear head', c: 'KIN' },
        { p: [g.cm, MT.y, top + 24], t: 'coiled-coil stalk' }, { p: [vc[0], vc[1], vc[2] + 6], t: 'cargo vesicle · 42 nm' },
        { p: [g.cm - 30, MT.y, MT.z + MT.R - 4], t: 'microtubule · 13 protofilaments', c: 'TUB' }];
        if (pAtp !== HIDE) o.push({ p: pAtp, t: 'ATP', hot: 1 });
        if (pAdp !== HIDE) o.push({ p: pAdp, t: 'ADP', hot: 1 }, { p: pPi, t: 'Pᵢ', hot: 1 });
        return o; },
    };
  }

  // ───────── factory: translation on the ER (hero 2) ─────────
  {
    const Rc = mols[special.poly[2]].base.slice(), mz = memAt(Rc[0], Rc[1]);
    const ring = []; for (let a = 0; a < 10; a++) { const an = a / 10 * 2 * Math.PI; ring.push([2.9 * Math.cos(an), 2.9 * Math.sin(an), 1.7, 1.15, 0], [2.9 * Math.cos(an + 0.3), 2.9 * Math.sin(an + 0.3), -1.7, 1.15, 0]); }
    addMol('sec61', [Rc[0], Rc[1], mz], [0, 0, 0, 1], { beads: ring, colors: [[0.5, 0.72, 1.0]], hero: 2, amp: 0.1, rot: 0, vol: 0, mass: 0, bound: 4.5 });
    const path = []; for (let z = Rc[2] - 4; z > mz - 3; z -= 0.9) path.push([Rc[0], Rc[1], z]);
    let p = [Rc[0], Rc[1], mz - 3.6]; const cc = [Rc[0], Rc[1], mz - 11.5];
    while (path.length < 96) { let q = p; for (let k = 0; k < 40; k++) { const cand = add3(p, norm3([r() - 0.5, r() - 0.5, r() - 0.5]), 0.9); if (cand[2] < mz - 3.4 && dist3(cand, cc) < 7.5) { q = cand; break; } } p = q; path.push(p); }
    const NB = 70, chain = []; for (let k = 0; k < NB; k++) chain.push(bead('chain', 2, 0.52, [1.0, 0.42, 0.74]));
    const tIn = actor('1EHZ', 2), ef = actor('4C0S', 2), tOut = actor('1EHZ', 2);
    const dA = norm3([0.25, -1, 0.3]), dE = norm3([-0.3, 1, 0.35]);
    const PA = add3(Rc, dA, 15.5), S0 = add3(PA, [18, -30, 28]), EA = add3(PA, [-18, -24, 30]);
    const PE = add3(Rc, dE, 15.5), E2 = add3(PE, [-14, 26, 28]);
    const P = 8; let L = {};
    S.factory = { hero: 2, period: P, marks: [0, 0.30 * P, 0.42 * P, 0.55 * P, 0.70 * P], center: () => [Rc[0], Rc[1], Rc[2] - 10],
      update(t) {
        const ph = (t % P) / P, cyc = Math.floor(t / P);
        const pt = ph < 0.30 ? travel(S0, PA, ph / 0.30, t, 1.7, 4) : ph < 0.42 ? PA : ph < 0.55 ? mix3(PA, Rc, ss(0, 1, seg(ph, 0.42, 0.55))) : Rc;
        put(tIn, pt, ph < 0.3 ? tumble(0.4, t) : undefined);
        const pe = ph < 0.42 ? add3(pt, dA, 4.8) : ph < 0.85 ? travel(add3(PA, dA, 4.8), EA, seg(ph, 0.42, 0.85), t, 2.9, 3) : HIDE;
        put(ef, pe, tumble(1.3, t * 0.5));
        const po = ph < 0.68 ? Rc : ph < 0.78 ? mix3(Rc, PE, ss(0, 1, seg(ph, 0.68, 0.78))) : travel(PE, E2, seg(ph, 0.78, 1), t, 6.1, 3.5);
        put(tOut, po, ph > 0.78 ? tumble(2.2, t) : undefined);
        const G = 12 + (cyc % 56) + ss(0, 1, seg(ph, 0.55, 0.70));
        for (let k = 0; k < NB; k++) { const a = G - k; put(chain[k], a >= 0 ? pathAt(path, a) : HIDE); }
        if (ph < 0.42) pushers.push([pe[0], pe[1], pe[2], 6]);
        L = { ph, pt, pe, po, tip: pathAt(path, Math.max(G - 4, 22)) };
      },
      labels() { const { ph, pt, pe, po, tip } = L; const o = [
        { p: [Rc[0], Rc[1], Rc[2] + 15], t: '80S ribosome', c: '4UG0' }, { p: add3(mix3(Rc, mols[special.poly[3]].base, 0.5), [0, 3, 8]), t: 'mRNA' },
        { p: [Rc[0] + 7, Rc[1], mz], t: 'Sec61 channel (schematic)' }, { p: tip, t: 'new protein chain', hot: 1 },
        { p: [Rc[0] - 30, Rc[1], mz - 12], t: 'ER lumen', dim: 1 }, { p: [Rc[0] - 34, Rc[1], mz + 22], t: 'cytosol', dim: 1 }];
        if (ph < 0.55) o.push({ p: pt, t: 'charged tRNA', hot: 1 });
        if (pe !== HIDE) o.push({ p: pe, t: ph < 0.42 ? 'eEF1A · GTP' : 'eEF1A · GDP', hot: 1 });
        if (ph > 0.70) o.push({ p: po, t: 'empty tRNA', hot: 1 });
        return o; },
    };
  }

  // ───────── folding chamber: TRiC → actin → filament (hero 5) ─────────
  {
    const tA = norm3(M['7LUM'].axis || [0, 1, 0]);
    const Tc = spot([50, 32, 52], 10); reserve(Tc, 10);
    const tric = addMol('7LUM', Tc, [0, 0, 0, 1], { hero: 5, scr: true }); mols[tric].pos = Tc;
    const e1 = norm3(cross3(tA, Math.abs(tA[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0])), e2 = cross3(tA, e1);
    const Tin = add3(Tc, tA, 3.6), Tm = add3(Tc, tA, 11.5), Far = add3(add3(Tc, tA, 38), e2, 14);
    // short actin filament whose barbed end grows toward the chamber mouth
    const rise = c.actinRise, N0 = 14, NSLOT = 6;
    let Ft, g, ok = false;
    for (let k = 0; k < 24 && !ok; k++) { const an = k / 24 * 2 * Math.PI, side = add3(e1.map((x) => x * Math.cos(an)), e2, Math.sin(an));
      Ft = add3(add3(Tc, tA, 15), side, 24); g = norm3(add3(side.map((x) => -x), tA, 0.25)); ok = true;
      for (let s = 2; s < (N0 + NSLOT) * rise; s += 4) { const q = add3(Ft, g, -s); if (!inBox(q, 4) || !free(q, 4.5)) { ok = false; break; } } }
    const Fbase = add3(Ft, g, -(N0 + NSLOT - 1) * rise), poses = c.filament(Fbase, g, N0 + NSLOT);   // grows toward its barbed end
    for (let k = 0; k < N0; k++) addMol('6DJO', poses[k].p, poses[k].q, { hero: 5, amp: 0.1, rot: 0 });
    for (let s = 0; s < (N0 + NSLOT) * rise; s += 4) reserve(add3(Fbase, g, s), 4.5);
    const mono = []; for (let j = 0; j < NSLOT; j++) mono.push(addMol('6DJO', HIDE, [0, 0, 0, 1], { hero: 5, scr: true }));
    const NBL = 14, off = [], blob = [];
    for (let k = 0; k < NBL; k++) { off.push(norm3([r() - 0.5, r() - 0.5, r() - 0.5]).map((x) => x * (2 + 3.2 * r()))); blob.push(bead('unfolded', 5, 0.8, [1.0, 0.62, 0.72])); }
    const P = 16; let L = {};
    const slot = (j) => [poses[N0 + j].p, poses[N0 + j].q];
    S.tric = { hero: 5, period: P, marks: [0, 0.14 * P, 0.40 * P, 0.66 * P, 0.76 * P], center: () => add3(mix3(Tc, Ft, 0.5), tA, 4),
      update(t) {
        const ph = (t % P) / P, cyc = Math.floor(t / P) % NSLOT;
        let C = null, Lz = 1;
        if (ph < 0.28) C = travel(Far, Tm, ph / 0.28, t, 0.7, 4);
        else if (ph < 0.40) { const u = ss(0, 1, seg(ph, 0.28, 0.40)); C = mix3(Tm, Tin, u); Lz = lerp(1, 0.4, u); }
        else if (ph < 0.66) { C = Tin; Lz = 0.4 - 0.12 * seg(ph, 0.4, 0.66); }
        blob.forEach((i, k) => put(i, C ? add3(add3(C, off[k], Lz), wob(k * 1.9, t * 1.6), 0.5 * Lz) : HIDE));
        if (C && ph < 0.34) pushers.push([C[0], C[1], C[2], 6.5]);
        put(tric, Tc, qaxis(tA, 0.3 * Math.sin(Math.PI * seg(ph, 0.40, 0.66))));
        let mp = null;
        mono.forEach((i, j) => { const [Pk, qk] = slot(j);
          if (j < cyc) put(i, Pk, qk); else if (j > cyc || ph < 0.66) put(i, HIDE);
          else { mp = ph < 0.74 ? mix3(Tin, Tm, ss(0, 1, seg(ph, 0.66, 0.74))) : travel(Tm, Pk, seg(ph, 0.74, 0.97), t, 4.4, 3.5);
            put(i, mp, qmul(qk, qaxis([0, 1, 0], (1 - ss(0.74, 0.92, ph)) * 2.4 * Math.sin(t * 0.9 + 1)))); pushers.push([mp[0], mp[1], mp[2], 4.5]); } });
        L = { ph, C, mp, tip: slot(cyc)[0] };
      },
      labels() { const { ph, C, mp, tip } = L; const o = [
        { p: add3(Tc, tA, -9), t: ph > 0.40 && ph < 0.66 ? 'TRiC · lid closed, ATP bound' : 'TRiC / CCT chaperonin' },
        { p: tip, t: 'actin filament · barbed end' }];
        if (C && ph < 0.4) o.push({ p: C, t: 'unfolded actin chain', hot: 1 });
        if (mp) o.push({ p: mp, t: 'folded actin', hot: 1 });
        return o; },
    };
  }

  // ───────── relay: glycolysis (hero 6) ─────────
  {
    const ENZ = [['1HKB', 'Hexokinase 1'], ['1IAT', 'GPI'], ['4XYJ', 'PFK-1'], ['4ALD', 'Aldolase A'], ['1WYI', 'TPI'], ['1U8F', 'GAPDH'], ['3C39', 'PGK1'], ['1YFK', 'PGAM1'], ['3B97', 'Enolase 1'], ['1T5A', 'PKM2'], ['1I10', 'LDHA']];
    const Gc = [22, -46, -36], E = [];
    ENZ.forEach(([type, name], i) => { const th = i / ENZ.length * 2 * Math.PI - 2.2, bd = M[type].bound_nm;
      const p = spot([Gc[0] + 35 * Math.cos(th), Gc[1] + 25 * Math.sin(th), Gc[2] + 3 * Math.sin(2 * th)], bd * 0.72, 5);
      reserve(p, bd * 0.72); addMol(type, p, quatRandom(r), { hero: 6, amp: 0.35, rot: 0.04 });
      E.push({ p, name, type, top: add3(p, [0, 0, bd * 0.72]) }); });
    const out0 = norm3([E[0].p[0] - Gc[0], E[0].p[1] - Gc[1], 0]), outN = norm3([E[10].p[0] - Gc[0], E[10].p[1] - Gc[1], 0]);
    const En = add3(add3(E[0].top, out0, 20), [0, 0, 24]), Ex = add3(add3(E[10].top, outN, 22), [0, 0, 26]);
    const stopsA = [En, ...[0, 1, 2, 3, 5, 6, 7, 8, 9, 10].map((i) => E[i].top), Ex];
    const namesA = ['glucose', 'glucose-6-phosphate', 'fructose-6-phosphate', 'fructose-1,6-bisphosphate', 'glyceraldehyde-3-phosphate', '1,3-bisphosphoglycerate', '3-phosphoglycerate', '2-phosphoglycerate', 'phosphoenolpyruvate', 'pyruvate', 'lactate'];
    const stopsB = [E[3].top, E[4].top, E[5].top, E[6].top, E[7].top, E[8].top, E[9].top, E[10].top, Ex];   // starts at hop 4
    const namesB = ['DHAP', 'glyceraldehyde-3-phosphate', '1,3-bisphosphoglycerate', '3-phosphoglycerate', '2-phosphoglycerate', 'phosphoenolpyruvate', 'pyruvate', 'lactate'];
    const mA = bead('metab', 6, 0.75, [1.0, 0.97, 0.55]), mB = bead('metab', 6, 0.75, [1.0, 0.85, 0.45]);
    const aIn = small('atp', ATP_B, 6), aOut = small('atp', ATP_B, 6);
    const hopT = 2.2, NH = 12, P = hopT * NH, MOVE = 0.62;
    const TALLY = [0, -1, -1, -2, -2, -2, -1, 0, 0, 1, 2, 2];
    const along = (stops, h, u, t, ph) => (u < MOVE ? travel(stops[h], stops[h + 1], u / MOVE, t, ph, 2.6) : stops[h + 1]);
    let L = {};
    S.relay = { hero: 6, period: P, marks: [0, 1, 3, 5, 6, 7, 9, 10].map((h) => h * hopT), center: (t) => { const tt = ((t % P) + P) % P, h = Math.floor(tt / hopT), u = tt / hopT - h;   // the camera rides along with the sugar
        const lead = h < 11 ? mix3(stopsA[h], stopsA[h + 1], ss(0, MOVE, u)) : mix3(Ex, En, ss(0, 1, u)); return [lerp(Gc[0], lead[0], 0.62), lerp(Gc[1], lead[1], 0.62), Gc[2] + 4]; },
      update(t) {
        const tt = t % P, h = Math.floor(tt / hopT), u = tt / hopT - h;
        const pa = h < 11 ? along(stopsA, h, u, t, 1.1) : HIDE, pb = h >= 4 ? along(stopsB, h - 4, u, t, 4.7) : HIDE;
        put(mA, pa); put(mB, pb);
        // ATP spent at hexokinase (hop 0) and PFK-1 (hop 2); ATP made at PGK1 (hops 6,7) and PKM2 (hops 9,10)
        let pin = HIDE, pout = HIDE, tin = null;
        if (h === 0 || h === 2) { tin = E[h].top; pin = u < MOVE + 0.2 ? travel(add3(tin, [-10, 8, 26]), add3(tin, [1.2, 0.6, 0.6]), u / (MOVE + 0.2), t, 8.3, 2) : HIDE; }
        if (h === 6 || h === 7 || h === 9 || h === 10) { const src = E[h < 8 ? 6 : 9].top; pout = travel(add3(src, [0.8, 0.8, 0.8]), add3(src, [9, -7, 28]), u / 0.9, t, 9.9, 2); if (u > 0.9) pout = HIDE; }
        put(aIn, pin, tumble(3, t)); put(aOut, pout, tumble(4, t));
        L = { h, u, pa, pb, pin, pout };
      },
      labels() { const { h, u, pa, pb, pin, pout } = L; const o = E.map((e) => ({ p: add3(e.top, [0, 0, 1.5]), t: e.name, c: e.type }));
        if (pa !== HIDE) o.push({ p: pa, t: namesA[h], hot: 1 });
        if (pb !== HIDE) o.push({ p: pb, t: namesB[h - 4], hot: 1 });
        if (pin !== HIDE) o.push({ p: pin, t: 'ATP in', hot: 1 });
        if (pout !== HIDE) o.push({ p: pout, t: '+ATP', hot: 1 });
        const tal = TALLY[h];
        o.push({ p: [Gc[0], Gc[1], Gc[2] + 2], t: 'ATP balance: ' + (tal > 0 ? '+' : tal < 0 ? '−' : '') + Math.abs(tal), big: 1 });
        return o; },
    };
  }

  // ───────── shredder: ubiquitin → 26S proteasome (hero 4) ─────────
  {
    const pm = M['5GJR'], pa0 = norm3(pm.axis || [1, 0, 0]), ext = pm.ext || [-21, 21];
    const W = norm3([0.9, 0.3, 0.35]), Pc = [-48, 62, 18], q = qFromTo(pa0, W);
    addMol('5GJR', Pc, q, { hero: 4, amp: 0.2, rot: 0.008 });
    for (let s = ext[0]; s <= ext[1]; s += 5) reserve(add3(Pc, W, s), 8);
    const half = Math.max(Math.abs(ext[0]), Math.abs(ext[1])) + 1.5, E1 = add3(Pc, W, half), E2 = add3(Pc, W, -half);
    const U = norm3(cross3(W, [0, 0, 1])), Bc = add3(E1, W, 4.2), Far = add3(add3(Bc, W, 28), U, 16);
    const coil = [E1]; let p = E1;
    while (coil.length < 30) { let qn = p; for (let k = 0; k < 40; k++) { const cand = add3(p, norm3([r() - 0.5, r() - 0.5, r() - 0.5]), 0.85); if (dist3(cand, Bc) < 3.8 && dot3(add3(cand, E1, -1), W) > 0.2) { qn = cand; break; } } p = qn; coil.push(p); }
    coil.reverse();
    const path = coil.slice(); for (let s = 0.8; s < 2 * half; s += 0.8) path.push(add3(E1, W, -s));
    const NP = path.length, NB = 30, sub = [], dirs = [];
    for (let k = 0; k < NB; k++) { sub.push(bead('unfolded', 4, 0.62, [0.72, 0.8, 0.95])); dirs.push(norm3([r() - 0.5, r() - 0.5, r() - 0.5])); }
    const ub = [0, 1, 2, 3].map(() => actor('1UBQ', 4, { vol: 0, mass: 0 }));
    const P = 18; let L = {};
    S.shred = { hero: 4, period: P, marks: [0, 0.2 * P, 0.36 * P, 0.44 * P, 0.6 * P], center: () => add3(Pc, W, 8),
      update(t) {
        const ph = (t % P) / P, adv = 110 * ss(0.36, 0.94, ph);
        const a0 = 1 - ss(0, 1, seg(ph, 0, 0.25)), w = wob(2.2, t), kw = 4 * Math.sin(Math.PI * seg(ph, 0, 0.25));
        const D = [(Far[0] - Bc[0]) * a0 + w[0] * kw, (Far[1] - Bc[1]) * a0 + w[1] * kw, (Far[2] - Bc[2]) * a0 + w[2] * kw];
        let first = null, pep = null;
        for (let k = 0; k < NB; k++) { const a = k + adv; let pos;
          if (a < NP - 1) pos = add3(add3(pathAt(path, a), D), wob(k * 0.9, t * 2), a < 30 ? 0.18 : 0);
          else { const e = a - (NP - 1); pos = e > 46 ? HIDE : add3(add3(add3(E2, W, -0.4 * e), dirs[k], 0.5 * e), wob(k * 1.3, t), 0.03 * e); if (e < 30 && !pep) pep = pos; }
          put(sub[k], pos); if (k === 0) first = pos; }
        const cut = seg(ph, 0.44, 0.66), away = add3(add3(E1, U, 30), W, 16);
        const ubp = ub.map((i, j) => { const home = add3(add3(pathAt(path, 0), D), U, 2.3 + 2.9 * j);
          const pos = ph < 0.44 ? home : ph < 0.66 ? travel(home, add3(away, U, 2.9 * j), cut, t, 5 + j, 2.5) : HIDE; put(i, pos, tumble(j, t * 0.4)); return pos; });
        if (ph < 0.5) pushers.push([Bc[0] + D[0], Bc[1] + D[1], Bc[2] + D[2], 6]);
        L = { ph, blob: add3(Bc, D), ubp, pep };
      },
      labels() { const { ph, blob, ubp, pep } = L; const o = [{ p: add3(Pc, [0, 0, 7]), t: '20S core · 6 protease sites inside' }, { p: add3(add3(Pc, W, 14), [0, 0, 9]), t: '19S cap · receptors + 6 ATPases' }];
        if (ph < 0.6) o.push({ p: blob, t: ph < 0.36 ? 'tagged protein' : 'being unfolded', hot: 1 });
        if (ubp[1] !== HIDE) o.push({ p: ubp[2], t: ph < 0.44 ? 'ubiquitin × 4' : 'ubiquitin, recycled', hot: 1 });
        if (pep && ph > 0.6) o.push({ p: pep, t: 'peptides', hot: 1 });
        return o; },
    };
  }

  // ───────── storm: one protein's random walk (hero 7) — built after packing so it threads the real gaps ─────────
  function post() {
    const tr = actor('1EMA', 7, { colors: [[0.35, 1.0, 0.45]] });
    const p0 = spot([-58, -66, -18], 3, 8), R = 40, N = 1000, raw = [p0]; let p = p0;
    for (let i = 1; i < N; i++) { let q = p; for (let k = 0; k < 14; k++) { const cand = add3(p, norm3([r() - 0.5, r() - 0.5, r() - 0.5]), 1.15); if (dist3(cand, p0) < R && inBox(cand, 3) && free(cand, 2.1)) { q = cand; break; } } p = q; raw.push(p); }
    const path = raw.map((x, i) => (i && i < N - 1 ? [(raw[i - 1][0] + 2 * x[0] + raw[i + 1][0]) / 4, (raw[i - 1][1] + 2 * x[1] + raw[i + 1][1]) / 4, (raw[i - 1][2] + 2 * x[2] + raw[i + 1][2]) / 4] : x));
    const ctr = [0, 0, 0]; path.forEach((x) => { ctr[0] += x[0] / N; ctr[1] += x[1] / N; ctr[2] += x[2] / N; });
    const NT = 60, trail = []; for (let k = 0; k < NT; k++) trail.push(bead('trail', 7, 0.5 * (1 - k / NT) + 0.22, [0.35, 1.0, 0.45]));
    const P = 36, tri = (x) => { x = ((x % 1) + 1) % 1; return 1 - Math.abs(2 * x - 1); };
    const at = (t) => pathAt(path, tri(t / P) * (N - 1));
    let cur = p0;
    S.storm = { hero: 7, period: 24, marks: [0, 6, 12, 18], center: (t) => mix3(ctr, at(t), 0.5),
      update(t) { cur = at(t); put(tr, cur, tumble(0.3, t * 1.4)); trail.forEach((i, k) => put(i, at(t - (k + 2) * 0.09))); pushers.push([cur[0], cur[1], cur[2], 3.2]); },
      labels: () => [{ p: cur, t: 'one 27 kDa protein', hot: 1 }],
      rms: Math.sqrt(path.reduce((a, x) => a + dist3(x, p0) ** 2, 0) / N) };
  }

  return { S, pushers, post, updateAll(t) { pushers.length = 0; for (const k in S) S[k].update(t); } };
}
