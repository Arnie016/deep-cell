// Deep Cell — one continuous log-zoom from a real FIB-SEM HeLa cell into a crowded molecular interior,
// then mechanism episodes played out step by step inside that crowd.
//   EM world (µm): nested real EM slices + real 3D organelle meshes, all in jrc_hela-2 coordinates.
//   Molecular world (nm): every protein is a molecular surface computed from its PDB structure (tools/build_surfaces.py),
//   drawn as instanced meshes; lipids, mRNA and small metabolites are sphere impostors.
// One zoom variable: lm = log10(view width in nm). Progress is measured in episodes: e ∈ [0, NE].
import * as THREE from 'three';
import { clamp, lerp, ss, rng, quatRandom, qmul, qaxis, qrot, qFromTo, add3 } from './util.js';
import { EPISODES, CARDS, INFO, ORGANELLES, SOURCES, REPO } from './data.js';
import { buildScenes } from './scenes.js';

const V = '?v=32';
const $ = (id) => document.getElementById(id);
const NE = EPISODES.length;
const QS = new URLSearchParams(location.search), CLEAN = QS.has('clean'), KEEP_LBL = QS.has('labels');   // ?clean hides the interface (video capture); &labels keeps name tags
const SMALL = innerWidth < 760;

// ───────────────────────── timeline ─────────────────────────
// keyframes in episode units. cx,cz = EM centre (nm); tilt/az degrees; mesh = 3D organelles; ex = exploded view;
// mol = molecular-layer weight; mt = molecular camera target (nm, or a scene name); fill = soluble crowd shown; hero = spotlighted scene.
const L3C = [11656, 15539];
const KF = [
  { e: 0.00, lm: 5.0, cx: 24000, cz: 16700, tilt: 75, az: -28, mesh: 1, ex: 1, mol: 0, fill: 0, hero: 0, dim: 0, mt: [0, 0, 0] },
  { e: 0.05 },
  { e: 0.26, lm: 4.84, tilt: 52, az: 0, ex: 0 },
  { e: 0.38, lm: 4.78, tilt: 0, mesh: 0 },
  { e: 0.50, lm: 4.74 },
  { e: 0.64, lm: 4.70, cz: 16900, tilt: 58, az: -30, mesh: 1 },
  { e: 0.80, lm: 4.18, tilt: 54, az: 10, focus: 'golgi_seg' },
  { e: 0.95, lm: 4.30, tilt: 50, az: 40 },
  { e: 1.15, lm: 4.12, cx: 12160, cz: 16640, tilt: 0, az: 0, mesh: 0 },
  { e: 1.40, lm: 3.62, cx: 11656, cz: 15542 },
  { e: 1.65, lm: 3.30, cx: 10700, cz: 16200 },
  { e: 1.95, lm: 2.92, cx: L3C[0], cz: L3C[1] },
  { e: 2.20, lm: 2.40, mol: 1 },
  { e: 2.50, lm: 2.30, fill: 1 },
  { e: 2.80, lm: 2.05, tilt: 62, az: 20, mt: [0, -10, -10] },
  { e: 3.00 },
  { e: 3.30, lm: 1.95, tilt: 58, az: 0, mt: 'storm', hero: 7, dim: 0.55 }, { e: 4.00 },
  { e: 4.30, lm: 1.72, tilt: 74, mt: 'walker', hero: 1, dim: 0.78 }, { e: 5.00 },
  { e: 5.30, lm: 1.92, tilt: 86, mt: 'factory', hero: 2, dim: 0.75 }, { e: 6.00 },
  { e: 6.30, lm: 1.90, tilt: 64, mt: 'tric', hero: 5, dim: 0.75 }, { e: 7.00 },
  { e: 7.30, lm: 1.80, tilt: 50, mt: 'relay', hero: 6, dim: 0.78 }, { e: 8.00 },
  { e: 8.30, lm: 1.88, tilt: 68, mt: 'shred', hero: 4, dim: 0.75 }, { e: 9.00 },
];
for (let i = 1; i < KF.length; i++) KF[i] = { ...KF[i - 1], focus: undefined, ...KF[i] };
// the first version's scroll positions, kept so the making-of video can address the same shots
const OLD = [[0, 0.38], [0.07, 0.50], [0.15, 0.64], [0.23, 0.95], [0.30, 1.15], [0.38, 1.40], [0.46, 1.65], [0.54, 1.95], [0.60, 2.20], [0.68, 2.50], [0.77, 2.80], [0.86, 4.30], [0.89, 4.95], [0.95, 5.30], [1, 6.0]];
const oldToS = (o) => { let k = 0; while (k < OLD.length - 2 && o > OLD[k + 1][0]) k++; const [a, ea] = OLD[k], [b, eb] = OLD[k + 1]; return lerp(ea, eb, clamp((o - a) / (b - a))) / NE; };

// ───────────────────────── renderer ─────────────────────────
const canvas = $('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, SMALL ? 1.5 : 2));
renderer.autoClear = false;
const BG = new THREE.Color('#070c12');
const emScene = new THREE.Scene(), emCam = new THREE.PerspectiveCamera(36, 1, 0.001, 500);
const molScene = new THREE.Scene(), molCam = new THREE.PerspectiveCamera(36, 1, 0.5, 4000);
emScene.add(new THREE.HemisphereLight(0xdfefff, 0x2a2018, 1.4));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(0.4, 0.6, 1); emScene.add(sun);

// EM world mapping: data (x,y,z nm) -> three (x/1000, -z/1000, (y-Y0)/1000) µm. Proper rotation, no mirroring.
const Y0 = 3200;
const toEM = (x, y, z) => [x / 1000, -z / 1000, (y - Y0) / 1000];
const CELLC = new THREE.Vector3(24, -16.7, 0);

async function fetchBin(path) {   // raw binary where the host serves it, base64 JSON otherwise
  try { const r = await fetch(path + '.bin' + V); if (r.ok && !(r.headers.get('content-type') || '').includes('html')) return await r.arrayBuffer(); } catch (e) { /* fall through */ }
  const b64 = (await (await fetch(path + '.b64.json' + V)).json()).b64, bin = atob(b64), u8 = new Uint8Array(bin.length);
  for (let k = 0; k < bin.length; k++) u8[k] = bin.charCodeAt(k);
  return u8.buffer;
}

// ───────────────────────── EM pyramid ─────────────────────────
const emPlanes = []; let puncta, emMan, miniImg;
async function loadEM() {
  const man = emMan = await (await fetch('assets/em/manifest.json' + V)).json();
  const loader = new THREE.TextureLoader();
  await Promise.all(man.levels.map((L, i) => new Promise((res) => {
    loader.load(L.file + V, (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;
      const w = (L.x[1] - L.x[0]) / 1000, h = (L.z[1] - L.z[0]) / 1000;
      const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, depthTest: false, opacity: 0 });
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
      const [cx, cy] = toEM((L.x[0] + L.x[1]) / 2, Y0, (L.z[0] + L.z[1]) / 2);
      m.position.set(cx, cy, 0); m.renderOrder = i; m.userData = { lmIn: Math.log10(L.x[1] - L.x[0]), i };
      emScene.add(m); emPlanes[i] = m; if (i === 0) miniImg = tex.image; res();
    });
  })));
  const P = await (await fetch('assets/em/ribosome_puncta.json' + V)).json();   // ribosome puncta rings on the 4 nm window
  const pos = [], sg = 24, R0 = 0.016, R1 = 0.022;
  for (const [u, v] of P.centroids_px4nm) {
    const [x, y] = toEM(P.window_nm[0] + u * 4, Y0, P.window_nm[1] + v * 4);
    for (let k = 0; k < sg; k++) {
      const a0 = k / sg * Math.PI * 2, a1 = (k + 1) / sg * Math.PI * 2;
      const p00 = [x + R0 * Math.cos(a0), y + R0 * Math.sin(a0), 0], p01 = [x + R1 * Math.cos(a0), y + R1 * Math.sin(a0), 0];
      const p10 = [x + R0 * Math.cos(a1), y + R0 * Math.sin(a1), 0], p11 = [x + R1 * Math.cos(a1), y + R1 * Math.sin(a1), 0];
      pos.push(...p00, ...p01, ...p11, ...p00, ...p11, ...p10);
    }
  }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  puncta = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xff5a4a, transparent: true, opacity: 0, depthTest: false, side: THREE.DoubleSide }));
  puncta.renderOrder = 20; emScene.add(puncta); puncta.userData.n = P.centroids_px4nm.length;
}

// ───────────────────────── real organelle meshes (+ exploded view) ─────────────────────────
const meshGroup = new THREE.Group(); emScene.add(meshGroup);
const ORG = {};            // kind -> { mesh, mat, P, I, recs:[{id,start,count,min,max}], anchor, actr, info }
const orgMats = [], counts = {}, EX = { value: 0 };
// exploded diagram: [how far each piece slides out from the cell centre, lift of its whole layer in µm] — a stack of sheets, one per organelle type
const EXK = { pm_seg: [0, 22.5], endo_seg: [0.18, 15], vesicle_seg: [0.18, 15], 'mt-out_seg': [0.12, 7.5], er_seg: [0.03, 0], golgi_seg: [0.2, 0], mito_seg: [0.18, -7.5], er_mito_contacts: [0.18, -7.5], nucleus_seg: [0, -15] };
let hlMesh, contactPts;
function buildGeo(segs, buf) {
  let nvTot = 0, nfTot = 0; for (const s of segs) { nvTot += s.nv; nfTot += s.nf; }
  const P = new Float32Array(nvTot * 3), C = new Float32Array(nvTot * 3), I = new Uint32Array(nfTot * 3), recs = [];
  let o = 0, vo = 0, fo = 0;
  for (const s of segs) {
    const Vv = new Float32Array(buf, o, s.nv * 3); o += s.nv * 12;
    const Ff = new Uint32Array(buf, o, s.nf * 3); o += s.nf * 12;
    const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
    for (let k = 0; k < s.nv; k++) {
      const p = toEM(Vv[3 * k], Vv[3 * k + 1], Vv[3 * k + 2]);
      for (let a = 0; a < 3; a++) { P[3 * (vo + k) + a] = p[a]; if (p[a] < mn[a]) mn[a] = p[a]; if (p[a] > mx[a]) mx[a] = p[a]; }
    }
    for (let k = 0; k < s.nv; k++) for (let a = 0; a < 3; a++) C[3 * (vo + k) + a] = (mn[a] + mx[a]) / 2;
    for (let k = 0; k < Ff.length; k++) I[fo * 3 + k] = Ff[k] + vo;
    recs.push({ id: s.id, start: fo, count: s.nf, min: mn, max: mx, v0: vo, nv: s.nv });
    vo += s.nv; fo += s.nf;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setAttribute('aCtr', new THREE.BufferAttribute(C, 3));
  g.setIndex(new THREE.BufferAttribute(I, 1)); g.computeVertexNormals();
  return { g, P, I, recs };
}
async function loadMeshes() {
  const idx = await (await fetch('assets/meshes/index.json' + V)).json();
  await Promise.all(Object.entries(ORGANELLES).map(async ([kind, st]) => {
    if (!idx[kind] || !idx[kind].length) return;
    const { g, P, I, recs } = buildGeo(idx[kind], await fetchBin('assets/meshes/' + kind));
    const mat = new THREE.MeshStandardMaterial({ color: st.color, roughness: 0.55, metalness: 0, transparent: true, opacity: 0,
      side: st.double ? THREE.DoubleSide : THREE.FrontSide, depthWrite: st.opacity > 0.9 });
    mat.emissive = new THREE.Color(st.color); mat.emissiveIntensity = kind === 'er_mito_contacts' ? 0.8 : kind === 'nucleus_seg' ? 0.3 : 0.1;
    const xk = EXK[kind] || [1, 0];
    mat.onBeforeCompile = (sh) => { sh.uniforms.uEx = EX; sh.uniforms.uExC = { value: CELLC }; sh.uniforms.uExK = { value: new THREE.Vector2(xk[0], xk[1]) };
      sh.vertexShader = 'attribute vec3 aCtr; uniform float uEx; uniform vec3 uExC; uniform vec2 uExK;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n transformed += ((aCtr - uExC) * uExK.x + vec3(0.0, 0.0, uExK.y)) * uEx;'); };
    mat.userData.base = st.opacity; orgMats.push(mat);
    const mesh = new THREE.Mesh(g, mat); mesh.renderOrder = 30 + (st.opacity > 0.9 ? 0 : 5); mesh.frustumCulled = false; meshGroup.add(mesh);
    // label anchor: the highest vertex (toward the tilted camera) of the largest segment
    const big = recs[0]; let az = -1e9, anchor = [0, 0, 0];
    for (let k = big.v0; k < big.v0 + big.nv; k += 3) if (P[3 * k + 2] > az) { az = P[3 * k + 2]; anchor = [P[3 * k], P[3 * k + 1], P[3 * k + 2]]; }
    ORG[kind] = { mesh, mat, P, I, recs, anchor, actr: big.min.map((v, a) => (v + big.max[a]) / 2), xk, info: st }; counts[kind] = recs.length;
    if (kind === 'er_mito_contacts') {   // contact patches are only tens of nm: add fixed-size sparks so they read at cell scale
      const cp = new Float32Array(recs.length * 3); recs.forEach((r, k) => { for (let a = 0; a < 3; a++) cp[3 * k + a] = (r.min[a] + r.max[a]) / 2; });
      const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(cp, 3));
      contactPts = new THREE.Points(pg, new THREE.PointsMaterial({ color: st.color, size: 3.5, sizeAttenuation: false, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }));
      contactPts.renderOrder = 40; meshGroup.add(contactPts);
    }
  }));
  for (const k of KF) if (k.focus && ORG[k.focus]) { const r = ORG[k.focus].recs[0]; k.cx = (r.min[0] + r.max[0]) / 2 * 1000; k.cz = -(r.min[1] + r.max[1]) / 2 * 1000; }
  for (let i = 1; i < KF.length; i++) if (KF[i - 1].focus && !KF[i].focus && KF[i].e < 1) { KF[i].cx = KF[i - 1].cx; KF[i].cz = KF[i - 1].cz; }
  hlMesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55, depthTest: false }));
  hlMesh.visible = false; hlMesh.renderOrder = 60; meshGroup.add(hlMesh);
  if (!CLEAN && !SMALL) loadHD(idx);
}
async function loadHD(idx) {   // sharper levels of detail arrive in the background and replace the first-paint meshes
  for (const kind of Object.keys(ORG)) {
    const segs = idx[kind + '.hd']; if (!segs) continue;
    try { const { g, P, I, recs } = buildGeo(segs, await fetchBin('assets/meshes/' + kind + '.hd'));
      const o = ORG[kind]; o.mesh.geometry.dispose(); o.mesh.geometry = g; Object.assign(o, { P, I, recs }); hlMesh.visible = false; pickedOrg = null;
    } catch (e) { console.warn('HD mesh skipped', kind, e); }
  }
}

// ───────────────────────── molecular world ─────────────────────────
const MAXMOL = 16384, TW = 1024;
const tPosData = new Float32Array(TW * (MAXMOL / TW) * 4), tRotData = new Float32Array(TW * (MAXMOL / TW) * 4);
const tPos = new THREE.DataTexture(tPosData, TW, MAXMOL / TW, THREE.RGBAFormat, THREE.FloatType);
const tRot = new THREE.DataTexture(tRotData, TW, MAXMOL / TW, THREE.RGBAFormat, THREE.FloatType);
const mols = [];
let molStats = { vol: 0, mass: 0, n: 0 }, boxVol = 1, LIB = {}, SC = null, LAT = null, surfBuf = null, triCount = 0, beadCount = 0, molReady = false;
const special = {}, typeCount = {}, SURF = {}, heroIdx = {}; let crowdIdx = null;
const BOX = 180;
const MU = { tPos: { value: tPos }, tRot: { value: tRot }, uAlpha: { value: 1 }, uFill: { value: 1 }, uFogNear: { value: 50 }, uFogFar: { value: 200 },
  uClip: { value: 0 }, uClipB: { value: 0 }, uHero: { value: 0 }, uDim: { value: 0 }, uFog: { value: BG.clone() }, uSel: { value: -1 } };
const css = (c) => `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})`;

async function loadSurf() {
  const [idx, buf, lib] = await Promise.all([fetch('assets/surf.json' + V).then((r) => r.json()), fetchBin('assets/surf'), fetch('assets/molecules.json' + V).then((r) => r.json())]);
  surfBuf = buf; LAT = idx.lattice;
  for (const m of lib) LIB[m.pdb] = { axis: m.axis, ext: m.ext };
  for (const [id, e] of Object.entries(idx.mol)) {
    LIB[id] = { ...(LIB[id] || {}), ...e, id };
    const mk = (d) => { const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, d.v, d.nv * 3), 3));
      const col = new THREE.BufferAttribute(new Uint8Array(buf, d.c, d.nv * 3), 3, true); g.setAttribute('aCol', col); g.setAttribute('color', col);
      g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, d.f, d.nf * 3), 1)); g.computeVertexNormals(); g.userData.nf = d.nf; return g; };
    SURF[id] = { hi: mk(e.hi), lo: mk(e.lo) };
  }
}
const HEAD = /* glsl */`
  uniform sampler2D tPos, tRot; uniform float uFill, uHero, uSel;
  attribute float aMol; attribute float aRank; attribute float aHero;
  varying float vHero; varying float vSel; varying vec3 vColor;
  vec3 qrot(vec4 q, vec3 v){ return v + 2.0*cross(q.xyz, cross(q.xyz, v) + q.w*v); }
  // 1 = spotlighted actor (never cut, never dimmed); 0.5 = the ER membrane in the translation scene (cut open, not dimmed)
  void flags(){ float h = 0.0;
    if (uHero > 0.5) { if (abs(aHero - uHero) < 0.5) h = 1.0; else if (abs(aHero - 3.0) < 0.5 && abs(uHero - 2.0) < 0.5) h = 0.5; }
    vHero = h; vSel = abs(aMol - uSel) < 0.5 ? 1.0 : 0.0; }`;
const TAIL = /* glsl */`
  vec3 finish(vec3 col, float depth){
    float f = smoothstep(uFogNear, uFogFar, depth);
    if (vHero > 0.25) f *= 0.35;
    col = mix(col, uFog, f);
    if (vHero < 0.25 && vSel < 0.5) col = mix(col, vec3(dot(col, vec3(0.33))) * 0.42 + col * 0.14 + uFog * 0.5, uDim);
    if (vSel > 0.5) col = mix(col, vec3(1.0), 0.28) + 0.06;
    return col; }`;

async function buildCrowd() {
  await loadSurf();
  const M = LIB, r = rng(20261209);
  const B = BOX, ZLO = -66, ZHI = 90;   // box; ER membrane at z=-70
  boxVol = B * B * (ZHI - ZLO);
  const beads = { off: [], rad: [], col: [], mol: [] }, inst = {};
  const addMol = (type, base, q, o = {}) => {
    const i = mols.length, surf = !o.beads && SURF[type];
    mols.push({ type, base: base.slice(), pos: base.slice(), q0: q, amp: o.amp ?? 0.7, rot: o.rot ?? 0.12, scr: !!o.scr,
      ph: [r() * 100, r() * 100, r() * 100, r() * 100], soluble: !!o.soluble, rank: o.rank ?? 0, hero: o.hero || 0, tint: o.tint || null,
      bound: o.bound ?? (surf ? M[type].bound_nm : 0), vol: o.vol ?? (surf ? M[type].volume_nm3 : 0), mass: o.mass ?? (surf ? M[type].mass_kda : 0) });
    if (surf) (inst[type + (o.hero ? ':hi' : ':lo')] ||= []).push(i);
    else for (const b of o.beads) { const c = o.colors[Math.min(b[4] || 0, o.colors.length - 1)], j = 0.92 + 0.08 * r();
      beads.off.push(b[0], b[1], b[2]); beads.rad.push(b[3]); beads.col.push(c[0] * j, c[1] * j, c[2] * j); beads.mol.push(i); }
    typeCount[type] = (typeCount[type] || 0) + 1;
    return i;
  };
  // spatial hash for packing (effective spheres)
  const CELL = 8, grid = new Map(), placed = [];
  const key = (x, y, z) => `${Math.floor(x / CELL)},${Math.floor(y / CELL)},${Math.floor(z / CELL)}`;
  const reserve = (p, rad) => { placed.push([p[0], p[1], p[2], rad]); const k = key(...p); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(placed.length - 1); };
  const free = (p, rad) => {
    const R = Math.ceil((rad + 24) / CELL);
    const cx = Math.floor(p[0] / CELL), cy = Math.floor(p[1] / CELL), cz = Math.floor(p[2] / CELL);
    for (let a = -R; a <= R; a++) for (let b = -R; b <= R; b++) for (let c = -R; c <= R; c++) {
      const l = grid.get(`${cx + a},${cy + b},${cz + c}`); if (!l) continue;
      for (const j of l) { const s = placed[j], dx = s[0] - p[0], dy = s[1] - p[1], dz = s[2] - p[2], rr = s[3] + rad;
        if (dx * dx + dy * dy + dz * dz < rr * rr) return false; }
    }
    return true;
  };

  // 1) ER membrane: two leaflets of lipid head-group beads (~0.65 nm² per lipid), slightly wavy
  const memB = [], memC = [[0.93, 0.83, 0.55], [0.85, 0.7, 0.45]];
  const sp = SMALL ? 1.15 : 0.82, half = B / 2 + 30;
  const wave = (x, y) => 2.2 * Math.sin(x * 0.03) + 1.6 * Math.cos(y * 0.041 + 1.2);
  const memAt = (x, y) => -70 + wave(x, y);
  for (let x = -half; x < half; x += sp) for (let y = -half; y < half; y += sp * 0.866) {
    const xo = x + ((Math.round(y / (sp * 0.866)) & 1) ? sp / 2 : 0), zz = memAt(xo, y);
    memB.push([xo, y, zz + 2.1, 0.46 * sp / 0.82, 0], [xo + 0.2, y + 0.2, zz - 2.1, 0.46 * sp / 0.82, 1]);
  }
  addMol('membrane', [0, 0, 0], [0, 0, 0, 1], { hero: 3, beads: memB, colors: memC, amp: 0.15, rot: 0, vol: 0, mass: 0 });
  for (let x = -B / 2; x < B / 2; x += 6) for (let y = -B / 2; y < B / 2; y += 6) reserve([x, y, memAt(x, y)], 3.2);

  // 2) microtubule along +x (plus end) at (y=-28, z=4): every αβ-tubulin dimer placed by the lattice measured from PDB 3J6F,
  //    closed with 13 protofilaments — the 3-start helix and its seam fall out of the transforms.
  const Lm = LAT.mt, mtY = -28, mtZ = 4;
  const qW0 = qFromTo(Lm.axis, [1, 0, 0]), r0 = qrot(qW0, Lm.point.map((v) => -v));
  const qW = qmul(qaxis([1, 0, 0], Math.atan2(r0[1], r0[2])), qW0);          // protofilament 0 faces +z (toward the cargo)
  let pq = [0, 0, 0, 1], pp = [0, 0, 0];
  for (let pf = 0; pf < Lm.pf; pf++) {
    const off = qrot(qW, [pp[0] - Lm.point[0], pp[1] - Lm.point[1], pp[2] - Lm.point[2]]), q = qmul(qW, pq);
    for (let k = -16; k <= 16; k++) { const x = k * Lm.repeat + off[0]; if (Math.abs(x) > B / 2 + 22) continue;
      addMol('TUB', [x, mtY + off[1], mtZ + off[2]], q, { hero: 1, amp: 0.05, rot: 0, vol: 0, mass: 0 }); }
    pp = add3(qrot(Lm.lat.q, pp), Lm.lat.t); pq = qmul(Lm.lat.q, pq);
  }
  mols[0].vol = 0; special.mtVol = Math.PI * 12.5 * 12.5 * B * 0.75;
  const dockOff = qrot(qW, [Lm.dock[0] - Lm.point[0], Lm.dock[1] - Lm.point[1], Lm.dock[2] - Lm.point[2]]);
  const MT = { y: mtY, z: mtZ, R: Lm.dock_radius, top: mtZ + Lm.dock_radius + 2.2, q: qW, rep: Lm.repeat,
    site: (k) => [(k - 10) * Lm.repeat + dockOff[0], mtY + dockOff[1], mtZ + dockOff[2]] };
  for (let x = -B / 2; x < B / 2; x += 6) reserve([x, MT.y, MT.z], 15);
  special.MT = MT;

  // 3) actin filaments: each protomer placed by the helix measured between chains of PDB 6DJO (2.75 nm rise, −166.6° twist)
  const Hx = M['6DJO'].helix, hn = Hx.axis, hd = Hx.point[0] * hn[0] + Hx.point[1] * hn[1] + Hx.point[2] * hn[2];
  const hc = [Hx.point[0] - hd * hn[0], Hx.point[1] - hd * hn[1], Hx.point[2] - hd * hn[2]];   // axis point nearest protomer 0
  const filament = (origin, dir, count) => {   // protomer k sits k rises along `dir` (toward the barbed end) from `origin` on the axis
    const qA = qFromTo(hn, dir), out = []; let q = [0, 0, 0, 1], p = [0, 0, 0];
    for (let k = 0; k < count; k++) { out.push({ p: add3(origin, qrot(qA, [p[0] - hc[0], p[1] - hc[1], p[2] - hc[2]])), q: qmul(qA, q) }); p = add3(qrot(Hx.q, p), Hx.t); q = qmul(Hx.q, q); }
    return out;
  };
  const actinLines = [[[-95, 40, 55], [95, 70, 25]], [[-60, -95, 70], [30, 95, 40]], [[-95, 10, -40], [95, -30, -20]], [[50, -95, -30], [70, 95, 60]]];
  for (const [a, b] of actinLines) {
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], L = Math.hypot(...d), u = d.map((x) => x / L);
    for (const P of filament(a, u, Math.floor(L / Hx.rise))) addMol('6DJO', P.p, P.q, { amp: 0.1, rot: 0 });
    for (let t = 0; t < L; t += 4) reserve([a[0] + u[0] * t, a[1] + u[1] * t, a[2] + u[2] * t], 4.5);
  }

  // 4) polysome on the ER: ribosomes ~28 nm apart (Mahamid 2016), mRNA threaded between them
  const ribQ = qaxis([1, 0, 0], -0.4), poly = [];
  for (let k = 0; k < 5; k++) {
    const x = -50 + k * 27, y = 38 + 9 * Math.sin(k * 1.3), z = memAt(x, y) + 17;
    poly.push(addMol('4UG0', [x, y, z], qmul(qaxis([0, 0, 1], 0.35 * k + 0.2), ribQ), { amp: 0.3, rot: 0.02, hero: 2 })); reserve([x, y, z], 13);
  }
  special.poly = poly;
  const mB = [];
  for (let k = 0; k < poly.length - 1; k++) { const a = mols[poly[k]].base, b = mols[poly[k + 1]].base;
    for (let t = 0; t <= 1; t += 0.02) mB.push([lerp(a[0], b[0], t), lerp(a[1], b[1], t) + 6 * Math.sin(t * Math.PI), lerp(a[2], b[2], t) + 4 + 5 * Math.sin(t * Math.PI), 0.7, 0]); }
  addMol('mRNA', [0, 0, 0], [0, 0, 0, 1], { hero: 2, beads: mB, colors: [[1.0, 0.95, 0.4]], amp: 0.3, rot: 0, vol: 0, mass: 0 });
  for (let x = -B / 2; x < B / 2; x += 5) reserve([x, MT.y, MT.top + 26], 9);   // corridor so the crowd parts around the cargo's path

  // 5) mechanism scenes reserve their fixed machines before the crowd is poured in
  SC = buildScenes({ M, mols, addMol, reserve, free, r, special, MT, B, ZLO, ZHI, memAt, filament, actinRise: Hx.rise });

  // 6) other large machines, then a soluble crowd to the measured volume fraction
  const placeRandom = (type, count, effScale) => {
    const eff = M[type].bound_nm * effScale; let n = 0;
    for (let tries = 0; n < count && tries < count * 400; tries++) {
      const p = [(r() - 0.5) * B, (r() - 0.5) * B, ZLO + eff + r() * (ZHI - ZLO - 2 * eff)];
      if (!free(p, eff)) continue;
      reserve(p, eff); addMol(type, p, quatRandom(r), { rank: r() }); n++;
    }
  };
  placeRandom('4UG0', 9, 0.85); placeRandom('5GJR', 2, 0.7); placeRandom('7LUM', 3, 0.85);
  const mix = [['1U8F', 0.13], ['3B97', 0.08], ['1T5A', 0.07], ['4ALD', 0.08], ['2CG9', 0.08], ['1CLL', 0.10], ['1UBQ', 0.09], ['1EHZ', 0.15], ['4C0S', 0.08],
    ['1WYI', 0.04], ['3C39', 0.04], ['1YFK', 0.03], ['1I10', 0.05], ['1HKB', 0.02], ['1IAT', 0.03], ['4XYJ', 0.01]];
  const cum = []; let acc = 0; for (const [t, w] of mix) { acc += w; cum.push([t, acc]); }
  const target = 0.22 * boxVol;
  let occupied = mols.reduce((a, m) => a + (m.vol || 0), 0) + special.mtVol, fails = 0;
  while (occupied < target && fails < 250000 && mols.length < MAXMOL - 200) {
    const x = r() * acc, t = cum.find((c) => x <= c[1])[0], eff = M[t].bound_nm * 0.56;
    const p = [(r() - 0.5) * B, (r() - 0.5) * B, ZLO + eff + r() * (ZHI - ZLO - 2 * eff)];
    if (!free(p, eff)) { fails++; continue; }
    reserve(p, eff); addMol(t, p, quatRandom(r), { soluble: true, rank: r() }); occupied += M[t].volume_nm3;
  }
  SC.post();   // the Brownian tracer threads the gaps that are left
  molStats.n = mols.filter((m) => SURF[m.type] && !m.scr && m.type !== 'TUB' && m.type !== '6DJO').length;
  molStats.vol = occupied; molStats.mass = mols.reduce((a, m) => a + (m.scr ? 0 : m.mass || 0), 0);
  const sol = mols.filter((m) => m.soluble);
  molStats.solVol = sol.reduce((a, m) => a + m.vol, 0); molStats.solN = sol.length; molStats.solMass = sol.reduce((a, m) => a + m.mass, 0);

  // instanced molecular surfaces: one draw call per structure and level of detail
  const surfMat = new THREE.ShaderMaterial({ uniforms: MU, side: THREE.DoubleSide, transparent: true, depthWrite: true,
    vertexShader: HEAD + /* glsl */`
      attribute vec3 aCol; attribute vec3 aTint; uniform float uClip; varying vec3 vN; varying vec3 vV;
      void main(){
        int i = int(aMol + 0.5); ivec2 uv = ivec2(i % ${TW}, i / ${TW});
        vec4 P = texelFetch(tPos, uv, 0); vec4 Q = texelFetch(tRot, uv, 0);
        float pres = floor(P.w / 100.0) / 100.0, bnd = mod(P.w, 100.0);
        vec4 mv = modelViewMatrix * vec4(P.xyz + qrot(Q, position * pres), 1.0);
        vV = mv.xyz; vN = normalMatrix * qrot(Q, normal); vColor = aCol * aTint; flags();
        gl_Position = projectionMatrix * mv;
        // cut-away: a protein is shown whole or not at all, so the front of the crowd is made of complete shapes
        float cz = -(modelViewMatrix * vec4(P.xyz, 1.0)).z;
        if (!(aRank < 0.0 || aRank < uFill) || pres < 0.03 || (vHero < 0.75 && cz < uClip + bnd * 0.55)) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      }`,
    fragmentShader: /* glsl */`
      uniform float uAlpha, uFogNear, uFogFar, uDim; uniform vec3 uFog;
      varying float vHero; varying float vSel; varying vec3 vColor; varying vec3 vN; varying vec3 vV;` + TAIL + /* glsl */`
      void main(){
        float depth = -vV.z;
        vec3 d = normalize(vV), n = normalize(vN), col;
        if (!gl_FrontFacing) col = vColor * 0.5;                     // inside of a shell (only seen where the near plane cuts one)
        else {
          float facing = max(dot(n, -d), 0.0);
          vec3 L = normalize(vec3(0.35, 0.55, 0.75));
          col = vColor * (0.56 + 0.44 * max(dot(n, L), 0.0));
          col *= mix(0.40, 1.0, smoothstep(0.04, 0.42, facing));     // dark rim: reads as an outline, grooves stay visible
          col += 0.10 * pow(max(dot(reflect(-L, n), -d), 0.0), 18.0);
        }
        gl_FragColor = vec4(finish(col, depth), uAlpha);
      }` });
  for (const [k, list] of Object.entries(inst)) {
    const [type, lod] = k.split(':'), base = SURF[type][lod], g = new THREE.InstancedBufferGeometry();
    g.index = base.index; for (const a of ['position', 'normal', 'aCol']) g.setAttribute(a, base.attributes[a]);
    g.setAttribute('aMol', new THREE.InstancedBufferAttribute(new Float32Array(list), 1));
    g.setAttribute('aRank', new THREE.InstancedBufferAttribute(new Float32Array(list.map((i) => (mols[i].soluble ? mols[i].rank : -1))), 1));
    g.setAttribute('aHero', new THREE.InstancedBufferAttribute(new Float32Array(list.map((i) => mols[i].hero)), 1));
    g.setAttribute('aTint', new THREE.InstancedBufferAttribute(new Float32Array(list.flatMap((i) => mols[i].tint || [1, 1, 1])), 3));
    g.instanceCount = list.length; triCount += list.length * base.userData.nf;
    const mesh = new THREE.Mesh(g, surfMat); mesh.frustumCulled = false; molScene.add(mesh);
  }
  // sphere impostors for lipids, mRNA, nascent chains and small molecules
  const rank = new Float32Array(beads.mol.length).fill(-1), hero = new Float32Array(beads.mol.length);
  for (let i = 0; i < beads.mol.length; i++) hero[i] = mols[beads.mol[i]].hero;
  const geo = new THREE.InstancedBufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  geo.setAttribute('aOffset', new THREE.InstancedBufferAttribute(new Float32Array(beads.off), 3));
  geo.setAttribute('aRadius', new THREE.InstancedBufferAttribute(new Float32Array(beads.rad), 1));
  geo.setAttribute('aColor', new THREE.InstancedBufferAttribute(new Float32Array(beads.col), 3));
  geo.setAttribute('aMol', new THREE.InstancedBufferAttribute(new Float32Array(beads.mol), 1));
  geo.setAttribute('aRank', new THREE.InstancedBufferAttribute(rank, 1));
  geo.setAttribute('aHero', new THREE.InstancedBufferAttribute(hero, 1));
  geo.instanceCount = beadCount = beads.rad.length;
  const beadMat = new THREE.ShaderMaterial({ uniforms: MU, transparent: true, depthWrite: true,
    vertexShader: HEAD + /* glsl */`
      attribute vec3 aOffset; attribute float aRadius; attribute vec3 aColor;
      varying vec3 vCenter; varying float vR; varying vec3 vPos;
      void main(){
        int i = int(aMol + 0.5); ivec2 uv = ivec2(i % ${TW}, i / ${TW});
        vec4 P = texelFetch(tPos, uv, 0); vec4 Q = texelFetch(tRot, uv, 0);
        vec4 mv = modelViewMatrix * vec4(P.xyz + qrot(Q, aOffset), 1.0);
        float k = 1.0 + 1.6 * aRadius / max(-mv.z, aRadius * 2.0);
        vec3 vp = mv.xyz + vec3(position.xy * aRadius * k, 0.0);
        vCenter = mv.xyz; vR = aRadius; vPos = vp; vColor = aColor; flags();
        gl_Position = projectionMatrix * vec4(vp, 1.0);
      }`,
    fragmentShader: /* glsl */`
      uniform float uAlpha, uFogNear, uFogFar, uClipB, uDim; uniform vec3 uFog; uniform mat4 projectionMatrix;
      varying float vHero; varying float vSel; varying vec3 vColor; varying vec3 vCenter; varying float vR; varying vec3 vPos;` + TAIL + /* glsl */`
      void main(){
        vec3 d = normalize(vPos);
        float b = dot(d, vCenter); float c = dot(vCenter, vCenter) - vR*vR; float disc = b*b - c;
        if (disc < 0.0) discard;
        float sq = sqrt(disc); float t = b - sq; vec3 p = d * t; vec3 n = normalize(p - vCenter);
        float cut = 0.0;
        if (-p.z < uClipB && vHero < 0.75) {
          vec3 pb = d * (b + sq);
          if (-pb.z < uClipB) discard;
          p = d * (uClipB / -d.z); n = vec3(0.0, 0.0, 1.0); cut = 1.0;
        }
        vec4 clip = projectionMatrix * vec4(p, 1.0);
        gl_FragDepth = 0.5 * (clip.z / clip.w) + 0.5;
        vec3 L = normalize(vec3(0.35, 0.55, 0.75));
        vec3 col = vColor * (0.62 + 0.38 * max(dot(n, L), 0.0)) * mix(0.42, 1.0, smoothstep(0.08, 0.38, dot(n, -d)));
        if (cut > 0.5) col = vColor * 0.8;
        gl_FragColor = vec4(finish(col, -p.z), uAlpha);
      }` });
  const pts = new THREE.Mesh(geo, beadMat); pts.frustumCulled = false; molScene.add(pts);
  crowdIdx = []; for (let i = 0; i < mols.length; i++) { const m = mols[i]; if (SURF[m.type]) crowdIdx.push(i); if (m.hero && m.bound) (heroIdx[m.hero] ||= []).push(i); }
  for (const l of Object.values(heroIdx)) l.sort((a, b) => (mols[a].scr ? 0 : 1) - (mols[b].scr ? 0 : 1));   // moving actors first
  console.log('crowd', { molecules: mols.length, triangles: triCount, beads: beadCount, fraction: occupied / boxVol, fails });
  updateMolecules(0); molReady = true;
}

// deterministic jitter; scripted actors come from the scenes; moving actors shoulder the soluble crowd aside
function updateMolecules(t) {
  SC.updateAll(t);
  const PU = SC.pushers, np = PU.length;
  for (let i = 0; i < mols.length; i++) {
    const m = mols[i], ph = m.ph, o = i * 4;
    let x, y, z, q = m.q0;
    if (m.scr) { x = m.pos[0]; y = m.pos[1]; z = m.pos[2]; if (m.qs) q = m.qs; }
    else {
      x = m.base[0] + m.amp * (Math.sin(t * 1.7 + ph[0]) + 0.5 * Math.sin(t * 3.9 + ph[1] * 1.3));
      y = m.base[1] + m.amp * (Math.sin(t * 1.3 + ph[1]) + 0.5 * Math.sin(t * 4.3 + ph[2] * 1.1));
      z = m.base[2] + m.amp * (Math.sin(t * 1.5 + ph[2]) + 0.5 * Math.sin(t * 3.1 + ph[0] * 0.7));
      if (m.soluble) for (let k = 0; k < np; k++) {
        const P = PU[k], dx = x - P[0], dy = y - P[1], dz = z - P[2], d2 = dx * dx + dy * dy + dz * dz, R = P[3] + m.bound * 0.5;
        if (d2 < R * R) { const d = Math.sqrt(d2) || 1, s = R / d; x = P[0] + dx * s; y = P[1] + dy * s; z = P[2] + dz * s; }
      }
      if (m.rot) { const a = m.rot * Math.sin(t * 0.8 + ph[3]), b = m.rot * Math.sin(t * 0.6 + ph[0]); q = qmul(q, qmul(qaxis([1, 0, 0], a), qaxis([0, 1, 0], b))); }
    }
    tPosData[o] = x; tPosData[o + 1] = y; tPosData[o + 2] = z; tPosData[o + 3] = m.bound + 10000;   // w packs the bounding radius and a 0–1 'presence' (×10000)
    tRotData[o] = q[0]; tRotData[o + 1] = q[1]; tRotData[o + 2] = q[2]; tRotData[o + 3] = q[3];
  }
  tPos.needsUpdate = true; tRot.needsUpdate = true;
}

// Spotlight: any crowd molecule that would stand between the camera and an actor shrinks out of the sight line,
// so each mechanism is seen through a clear tunnel in the crowd rather than in an emptied box.
const hs = new Float32Array(96 * 5);
function clearSight(S, widthNm) {
  const k = ss(0.2, 0.6, S.dim); if (k <= 0 || !crowdIdx) return;
  const cp = molCam.position, reach = widthNm * 0.75; let nh = 0;
  for (const i of heroIdx[S.hero] || []) {
    const m = mols[i], o = i * 4, x = tPosData[o], y = tPosData[o + 1], z = tPosData[o + 2]; if (z > 5e4 || nh >= 96) continue;
    if (Math.abs(x - molTgt[0]) > reach || Math.abs(y - molTgt[1]) > reach || Math.abs(z - molTgt[2]) > reach) continue;
    const hx = x - cp.x, hy = y - cp.y, hz = z - cp.z, len = Math.hypot(hx, hy, hz), q = nh++ * 5;
    hs[q] = hx / len; hs[q + 1] = hy / len; hs[q + 2] = hz / len; hs[q + 3] = len; hs[q + 4] = m.bound * 0.85;
  }
  for (const i of crowdIdx) {
    const m = mols[i]; if (m.hero === S.hero) continue;
    const o = i * 4, vx = tPosData[o] - cp.x, vy = tPosData[o + 1] - cp.y, vz = tPosData[o + 2] - cp.z, v2 = vx * vx + vy * vy + vz * vz; let f = 1;
    for (let h = 0; h < nh; h++) { const q = h * 5, sdist = vx * hs[q] + vy * hs[q + 1] + vz * hs[q + 2], len = hs[q + 3];
      if (sdist <= 0 || sdist >= len + m.bound * 0.3) continue;
      const rr = hs[q + 4] * sdist / len + m.bound * 0.7, d2 = v2 - sdist * sdist, e = rr + 6;
      if (d2 < e * e) { const g = (Math.sqrt(Math.max(d2, 0)) - rr) / 6; if (g < f) f = g < 0 ? 0 : g; } }
    if (f < 1) tPosData[o + 3] = m.bound + 100 * Math.round((1 - (1 - f) * k) * 100);
  }
}

// ───────────────────────── camera / state from progress ─────────────────────────
function stateAt(s) {
  const e = s * NE;
  let k = 0; while (k < KF.length - 2 && e > KF[k + 1].e) k++;
  const A = KF[k], B = KF[k + 1], u = ss(0, 1, clamp((e - A.e) / (B.e - A.e)));
  const S = { e, u, mtA: A.mt, mtB: B.mt };
  for (const key of ['lm', 'tilt', 'az', 'mesh', 'mol', 'fill', 'ex']) S[key] = lerp(A[key], B[key], u);
  if (A.hero === B.hero) { S.hero = B.hero; S.dim = lerp(A.dim, B.dim, u); }   // spotlight hands over through a moment of full crowd
  else if (u < 0.5) { S.hero = A.hero; S.dim = A.dim * (1 - ss(0, 0.45, u)); }
  else { S.hero = B.hero; S.dim = B.dim * ss(0.55, 1, u); }
  // centre interpolates in the zoom-consistent way: keep the next centre fixed on screen
  const wA = 10 ** A.lm, wB = 10 ** B.lm, w = 10 ** S.lm;
  const f = Math.abs(wA - wB) < 1e-6 * wA ? u : clamp((wA - w) / (wA - wB));
  S.cx = lerp(A.cx, B.cx, f); S.cz = lerp(A.cz, B.cz, f);
  return S;
}
const molTarget = (spec, t) => (typeof spec === 'string' ? SC.S[spec].center(t) : spec);
function placeCam(cam, target, width, tiltDeg, azDeg, aspect) {
  const fov = cam.fov * Math.PI / 180;
  const dist = width / (2 * Math.tan(fov / 2) * Math.max(aspect, 0.6));
  const tl = tiltDeg * Math.PI / 180, az = azDeg * Math.PI / 180;
  const off = new THREE.Vector3(Math.sin(tl) * Math.sin(az), -Math.sin(tl) * Math.cos(az), Math.cos(tl)).multiplyScalar(dist);
  cam.position.set(target[0] + off.x, target[1] + off.y, target[2] + off.z);
  cam.up.set(-Math.cos(tl) * Math.sin(az), Math.cos(tl) * Math.cos(az), Math.sin(tl)); cam.lookAt(target[0], target[1], target[2]); cam.updateMatrixWorld();
  return dist;
}

let W = 1, H = 1;
function resize() {
  W = innerWidth; H = innerHeight; renderer.setSize(W, H, false);
  emCam.aspect = molCam.aspect = W / H; emCam.updateProjectionMatrix(); molCam.updateProjectionMatrix();
}
addEventListener('resize', resize); resize();

const orbit = { az: 0, tilt: 0 }, view = { x: 0, y: 0, w: 0, h: 0 };
let zoom = 0, zoomTo = 0;            // user zoom, in decades of view width (+ = further out)
let cur3D = 'none', curS = null, curT = 0, frameNo = 0, molTgt = [0, 0, 0];
function render(s, t) {
  const S = stateAt(s); curS = S; curT = t; frameNo++;
  zoom += (zoomTo - zoom) * 0.15; S.lmv = clamp(S.lm + zoom, 1.45, 5.1);
  const aspect = W / H, widthNm = 10 ** S.lmv, e = S.e;
  cur3D = S.mol > 0.6 ? 'mol' : S.mesh > 0.5 ? 'em' : 'none';
  if (cur3D === 'none') { orbit.az *= 0.9; orbit.tilt *= 0.9; }
  EX.value = S.ex * (1 + 0.05 * Math.sin(t * 0.7));
  // keep the subject clear of the map rail and the caption bar (and of the title on the landing screen)
  const vx = CLEAN ? 0 : W > 900 ? Math.round(lerp(80, W * 0.15, S.ex)) : 0, vy = CLEAN ? 0 : W > 900 ? Math.round(lerp(34, 0, S.ex)) : Math.round(H * 0.05);
  if (vx !== view.x || vy !== view.y || W !== view.w || H !== view.h) { Object.assign(view, { x: vx, y: vy, w: W, h: H }); for (const c of [emCam, molCam]) c.setViewOffset(W, H, -vx, vy, W, H); }   // the taken-apart cell breathes
  // EM camera
  const [tx, ty] = toEM(S.cx, Y0, S.cz);
  const emTilt = clamp(S.tilt * (1 - S.mol) + (cur3D === 'em' ? orbit.tilt : 0), 0, 86);
  const d = placeCam(emCam, [tx, ty, 3.75 * S.ex], widthNm / 1000, emTilt, S.az + (cur3D === 'em' ? orbit.az : 0) + (S.mesh > 0.01 ? t * 2.2 * S.mesh : 0), aspect);
  emCam.near = d / 200; emCam.far = d * 20; emCam.updateProjectionMatrix();
  for (const p of emPlanes) {
    if (!p) continue;
    const lmIn = p.userData.lmIn;
    let a = p.userData.i === 0 ? 1 : ss(lmIn + 0.32, lmIn + 0.02, S.lm);
    a *= (1 - 0.72 * S.mesh) * (1 - S.ex);   // let the 3D organelles show through
    a *= 1 - ss(0.25, 0.95, S.mol);          // hand over to the molecular model
    p.material.opacity = a; p.visible = a > 0.003;
  }
  const pr = ss(1.52, 1.62, e) * (1 - ss(1.84, 1.93, e));
  if (puncta) { puncta.material.opacity = pr * (0.6 + 0.4 * Math.sin(t * 4)); puncta.visible = pr > 0.01; }
  for (const m of orgMats) m.opacity = m.userData.base * S.mesh;
  if (contactPts) { contactPts.material.opacity = S.mesh * (1 - ss(0, 0.1, S.ex)) * (0.65 + 0.35 * Math.sin(t * 3)); contactPts.visible = S.ex < 0.1; }
  meshGroup.visible = S.mesh > 0.003;

  renderer.setClearColor(BG, 1); renderer.clear();
  renderer.render(emScene, emCam);

  // molecular layer
  if (molReady && S.mol > 0.002) {
    updateMolecules(t);
    const ta = molTarget(S.mtA, t), tb = molTarget(S.mtB, t);
    const target = molTgt = [lerp(ta[0], tb[0], S.u), lerp(ta[1], tb[1], S.u), lerp(ta[2], tb[2], S.u)];
    const tilt = clamp(S.tilt * S.mol + (cur3D === 'mol' ? orbit.tilt : 0), 0, 89);
    const md = placeCam(molCam, target, widthNm, tilt, S.az + t * 1.5 * S.mol + (cur3D === 'mol' ? orbit.az : 0), aspect);
    molCam.near = Math.max(0.3, md * 0.02); molCam.far = md + 600; molCam.updateProjectionMatrix();
    const topDown = 1 - ss(5, 40, tilt), zo = Math.max(0, 10 ** S.lmv / 10 ** S.lm - 1);   // zoomed out: lift fog + cut so the whole box shows
    MU.uFogNear.value = lerp(md * 0.55, md - 92, topDown) + zo * 200; MU.uFogFar.value = lerp(md * 1.35, md + 75, topDown) + zo * 400;
    clearSight(S, widthNm);
    MU.uAlpha.value = ss(0, 0.9, S.mol);
    MU.uClip.value = lerp(0, Math.max(md - lerp(34, 6, S.dim), molCam.near), 1 - topDown) * clamp(1 - zo * 1.5 * (1 - ss(0.2, 0.6, S.dim)));
    MU.uClipB.value = lerp(0, Math.max(md - lerp(34, 1.5, S.dim), molCam.near), 1 - topDown);   // membranes are sliced right at the subject
    MU.uHero.value = S.hero; MU.uDim.value = S.dim;
    MU.uFill.value = sparseOverride !== null ? sparseOverride : S.fill;
    MU.uSel.value = selMol;
    renderer.clearDepth();
    renderer.render(molScene, molCam);
  }
  hud(S, s, t);
  if (!CLEAN || KEEP_LBL) labels(S, t);
  if (!CLEAN) drawMini(S, t);
}

// ───────────────────────── labels: names pinned to the things themselves ─────────────────────────
const LBL = []; const v3 = new THREE.Vector3();
function label(k, p, cam, text, cls, color) {
  let el = LBL[k]; if (!el) { el = LBL[k] = document.createElement('div'); $('labels').appendChild(el); }
  v3.set(p[0], p[1], p[2]).project(cam);
  if (v3.z > 1 || Math.abs(v3.x) > 0.96 || v3.y > 0.82 || v3.y < -0.6) { el.style.display = 'none'; return; }
  el.style.display = 'block'; el.className = 'lbl ' + (cls || ''); el.style.color = color || '';
  if (el._t !== text) { el.textContent = text; el._t = text; }
  el.style.transform = `translate(${((v3.x + 1) / 2 * W).toFixed(1)}px, ${((1 - v3.y) / 2 * H).toFixed(1)}px)`;
}
let crowdPick = [];
function pickCrowdLabels() {   // one clear example of each molecule type, just behind the cut plane
  const cp = molCam.position, dir = molCam.getWorldDirection(new THREE.Vector3()), clip = MU.uClip.value, best = {};
  for (let i = 0; i < mols.length; i++) {
    const m = mols[i]; if (!SURF[m.type] || m.scr) continue;
    const o = i * 4, dx = tPosData[o] - cp.x, dy = tPosData[o + 1] - cp.y, dz = tPosData[o + 2] - cp.z, dep = dx * dir.x + dy * dir.y + dz * dir.z;
    if (dep < clip + m.bound * 0.6 || dep > clip + 30) continue;
    v3.set(tPosData[o], tPosData[o + 1], tPosData[o + 2]).project(molCam);
    if (Math.abs(v3.x) > 0.62 || v3.y > 0.55 || v3.y < -0.3) continue;
    if (!best[m.type] || dep < best[m.type].dep) best[m.type] = { i, dep, x: v3.x, y: v3.y };
  }
  const out = [];
  for (const b of Object.values(best).sort((a, c) => mols[c.i].bound - mols[a.i].bound)) { if (out.length < (SMALL ? 5 : 9) && out.every((q) => Math.hypot(q.x - b.x, (q.y - b.y) * 1.8) > 0.2)) out.push(b); }
  crowdPick = out.map((b) => b.i);
}
const HERO_SCENE = { 1: 'walker', 2: 'factory', 4: 'shred', 5: 'tric', 6: 'relay', 7: 'storm' };
function labels(S, t) {
  let k = 0;
  if (cur3D === 'em') { for (const [kind, o] of Object.entries(ORG)) { if (kind === 'pm_seg' && S.ex < 0.3) continue;
    const x = S.ex * o.xk[0], p = [o.anchor[0] + (o.actr[0] - CELLC.x) * x, o.anchor[1] + (o.actr[1] - CELLC.y) * x, o.anchor[2] + (o.actr[2] - CELLC.z) * x + o.xk[1] * S.ex];
    label(k++, p, emCam, o.info.n + (o.recs.length > 1 ? ' · ' + o.recs.length.toLocaleString() : ''), '', '#' + o.info.color.toString(16).padStart(6, '0')); } }
  else if (cur3D === 'mol' && S.dim > 0.4 && SC.S[HERO_SCENE[S.hero]]) { for (const L of SC.S[HERO_SCENE[S.hero]].labels(t)) if (L.p[2] < 1e4) label(k++, L.p, molCam, L.t, L.hot ? 'hot' : L.dim ? 'dimm' : L.big ? 'big' : '', L.c && LIB[L.c] ? css(LIB[L.c].col) : ''); }
  else if (cur3D === 'mol' && S.hero === 0 && S.fill > 0.95 && S.tilt > 40 && sparseOverride === null && Math.abs(zoom) < 0.1) {
    if (frameNo % 50 === 1 || !crowdPick.length) pickCrowdLabels();
    for (const i of crowdPick) label(k++, [tPosData[i * 4], tPosData[i * 4 + 1], tPosData[i * 4 + 2]], molCam, INFO[mols[i].type].n, '', css(LIB[mols[i].type].col));
  }
  for (; k < LBL.length; k++) LBL[k].style.display = 'none';
}

// ───────────────────────── map: where am I? ─────────────────────────
const mini = $('mini'), mctx = mini.getContext('2d');
function drawMini(S) {
  const dpr = Math.min(devicePixelRatio, 2), w = mini.clientWidth, h = mini.clientHeight;
  if (!w) return;
  if (mini.width !== w * dpr) { mini.width = w * dpr; mini.height = h * dpr; }
  mctx.setTransform(dpr, 0, 0, dpr, 0, 0); mctx.clearRect(0, 0, w, h);
  const widthNm = 10 ** S.lmv;
  if (S.mol < 0.5) {            // the whole real cell, with a frame showing the current view
    const L = emMan.levels[0], sx = w / (L.x[1] - L.x[0]), sy = h / (L.z[1] - L.z[0]);
    if (miniImg) { mctx.globalAlpha = 0.9; mctx.drawImage(miniImg, 0, 0, w, h); mctx.globalAlpha = 1; }
    const vw = widthNm * sx, vh = widthNm / (W / H) * sy, cx = (S.cx - L.x[0]) * sx, cy = (S.cz - L.z[0]) * sy;
    mctx.strokeStyle = '#7fe0c4'; mctx.lineWidth = 1.5;
    if (vw > 8) mctx.strokeRect(cx - vw / 2, cy - vh / 2, vw, vh);
    else { mctx.beginPath(); mctx.arc(cx, cy, 5, 0, 7); mctx.stroke(); mctx.beginPath(); mctx.moveTo(cx - 10, cy); mctx.lineTo(cx + 10, cy); mctx.moveTo(cx, cy - 10); mctx.lineTo(cx, cy + 10); mctx.stroke(); }
    $('miniT').textContent = 'WHOLE CELL · 48 µm';
  } else if (SC) {              // the 180 nm model box from above: every episode's stage, and the camera
    const m = 8, sc = (Math.min(w, h) - 2 * m) / BOX, ox = w / 2, oy = h / 2, X = (x) => ox + x * sc, Y = (y) => oy - y * sc;
    mctx.strokeStyle = 'rgba(160,190,210,.5)'; mctx.lineWidth = 1; mctx.strokeRect(X(-90), Y(90), BOX * sc, BOX * sc);
    mctx.strokeStyle = 'rgba(170,220,250,.8)'; mctx.lineWidth = 5; mctx.beginPath(); mctx.moveTo(X(-90), Y(special.MT.y)); mctx.lineTo(X(90), Y(special.MT.y)); mctx.stroke();
    mctx.fillStyle = 'rgba(247,224,184,.9)'; for (const i of special.poly) { mctx.beginPath(); mctx.arc(X(mols[i].base[0]), Y(mols[i].base[1]), 3.2, 0, 7); mctx.fill(); }
    mctx.font = '600 9px ui-monospace,Menlo,monospace'; mctx.textAlign = 'center'; mctx.textBaseline = 'middle';
    EPISODES.forEach((ep, i) => { if (!ep.scene) return; const c = SC.S[ep.scene].center(curT), on = HERO_SCENE[S.hero] === ep.scene && S.dim > 0.3;
      mctx.fillStyle = on ? '#ffb35c' : 'rgba(20,30,40,.9)'; mctx.strokeStyle = on ? '#ffb35c' : 'rgba(160,190,210,.7)'; mctx.lineWidth = 1;
      mctx.beginPath(); mctx.arc(X(c[0]), Y(c[1]), 7, 0, 7); mctx.fill(); mctx.stroke(); mctx.fillStyle = on ? '#111' : '#cfe0ea'; mctx.fillText(String(i + 1), X(c[0]), Y(c[1]) + 0.5); });
    mctx.strokeStyle = '#7fe0c4'; mctx.lineWidth = 1.5; mctx.beginPath(); mctx.arc(X(molTgt[0]), Y(molTgt[1]), Math.max(4, widthNm / 2 * sc), 0, 7); mctx.stroke();
    $('miniT').textContent = '180 nm OF CYTOPLASM · TOP VIEW';
  }
}
mini.addEventListener('click', (ev) => {   // click a stage on the map to go there
  if (!curS || curS.mol < 0.5 || !SC) { goTo(curS && curS.e < 0.6 ? 0.66 : 0.3); return; }
  const r = mini.getBoundingClientRect(), sc = (Math.min(r.width, r.height) - 16) / BOX, x = (ev.clientX - r.left - r.width / 2) / sc, y = -(ev.clientY - r.top - r.height / 2) / sc;
  let best = -1, bd = 30; EPISODES.forEach((ep, i) => { if (!ep.scene) return; const c = SC.S[ep.scene].center(curT), d = Math.hypot(c[0] - x, c[1] - y); if (d < bd) { bd = d; best = i; } });
  if (best >= 0) goTo(best + 0.34);
});

// ───────────────────────── picking: hover or tap anything for its name ─────────────────────────
const ray = new THREE.Raycaster(); let selMol = -1, pickedOrg = null;
function pickMol(nx, ny) {
  ray.setFromCamera({ x: nx, y: ny }, molCam);
  const o = ray.ray.origin, d = ray.ray.direction, fwd = molCam.getWorldDirection(new THREE.Vector3());
  const clip = MU.uClip.value, fill = MU.uFill.value, hero = MU.uHero.value;
  let bt = 1e9, bi = -1, btype = null;
  for (let i = 0; i < mols.length; i++) {
    const m = mols[i]; if (!m.bound || (m.soluble && m.rank >= fill) || tPosData[i * 4 + 3] < 5000) continue;
    const k = i * 4, cx = tPosData[k] - o.x, cy = tPosData[k + 1] - o.y, cz = tPosData[k + 2] - o.z; if (cz > 5e4) continue;
    const b = cx * d.x + cy * d.y + cz * d.z, R = m.bound * 0.78, disc = b * b - (cx * cx + cy * cy + cz * cz) + R * R;
    if (disc < 0 || b < 0) continue;
    const dep = cx * fwd.x + cy * fwd.y + cz * fwd.z;
    if (m.hero !== hero && dep < clip + m.bound * (SURF[m.type] ? 0.55 : -0.78)) continue;      // removed by the cut-away
    const t = b - Math.sqrt(disc); if (t < bt) { bt = t; bi = i; btype = m.type; }
  }
  if (bi === -1 && d.z < -0.01) { const t = (-70 - o.z) / d.z, x = o.x + d.x * t, y = o.y + d.y * t; if (Math.abs(x) < 120 && Math.abs(y) < 120) { bi = -2; btype = 'membrane'; } }
  return btype ? { i: bi, type: btype } : null;
}
function pickOrg(nx, ny) {
  ray.setFromCamera({ x: nx, y: ny }, emCam);
  const o = ray.ray.origin, d = ray.ray.direction, inv = [1 / d.x, 1 / d.y, 1 / d.z], oo = [o.x, o.y, o.z], cand = [];
  for (const [kind, g] of Object.entries(ORG)) {
    if (kind === 'pm_seg') continue;
    for (const r of g.recs) { let t0 = 0, t1 = 1e9;
      for (let a = 0; a < 3; a++) { let ta = (r.min[a] - 0.02 - oo[a]) * inv[a], tb = (r.max[a] + 0.02 - oo[a]) * inv[a]; if (ta > tb) { const x = ta; ta = tb; tb = x; } if (ta > t0) t0 = ta; if (tb < t1) t1 = tb; }
      if (t0 <= t1) cand.push({ kind, g, r, t0 }); }
  }
  cand.sort((a, b) => a.t0 - b.t0);
  let bt = 1e9, best = null, budget = 900000;
  for (const c of cand) {
    if (c.t0 > bt || budget <= 0) break;
    const { P, I } = c.g; budget -= c.r.count;
    for (let f = c.r.start, fe = c.r.start + c.r.count; f < fe; f++) {   // Möller–Trumbore
      const i0 = I[3 * f] * 3, i1 = I[3 * f + 1] * 3, i2 = I[3 * f + 2] * 3;
      const e1x = P[i1] - P[i0], e1y = P[i1 + 1] - P[i0 + 1], e1z = P[i1 + 2] - P[i0 + 2], e2x = P[i2] - P[i0], e2y = P[i2 + 1] - P[i0 + 1], e2z = P[i2 + 2] - P[i0 + 2];
      const px = d.y * e2z - d.z * e2y, py = d.z * e2x - d.x * e2z, pz = d.x * e2y - d.y * e2x, det = e1x * px + e1y * py + e1z * pz;
      if (det > -1e-12 && det < 1e-12) continue;
      const id = 1 / det, tx = oo[0] - P[i0], ty = oo[1] - P[i0 + 1], tz = oo[2] - P[i0 + 2], u = (tx * px + ty * py + tz * pz) * id; if (u < 0 || u > 1) continue;
      const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x, v = (d.x * qx + d.y * qy + d.z * qz) * id; if (v < 0 || u + v > 1) continue;
      const t = (e2x * qx + e2y * qy + e2z * qz) * id; if (t > 0 && t < bt) { bt = t; best = c; }
    }
  }
  return best;
}
function showOrgHighlight(c) {
  if (!hlMesh) return;
  if (!c) { hlMesh.visible = false; pickedOrg = null; return; }
  if (pickedOrg && pickedOrg.r === c.r) return;
  pickedOrg = c; const src = c.g.mesh.geometry, g = new THREE.BufferGeometry();
  g.setAttribute('position', src.attributes.position); g.setIndex(src.index); g.setDrawRange(c.r.start * 3, c.r.count * 3);
  hlMesh.geometry.dispose(); hlMesh.geometry = g; hlMesh.visible = true;
}
const fmtUm = (v) => (v >= 1 ? v.toFixed(1) + ' µm' : Math.round(v * 1000) + ' nm');
function describe(hit) {
  if (!hit) return null;
  if (hit.kind) { const r = hit.r, span = Math.max(r.max[0] - r.min[0], r.max[1] - r.min[1], r.max[2] - r.min[2]), n = hit.g.recs.length;
    return { n: hit.g.info.n, g: (n > 1 ? `1 of ${n.toLocaleString()} · ` : '') + `spans ${fmtUm(span)}`, d: hit.g.info.d, tag: 'REAL · segmented from this cell', meta: `segment ${r.id} · Janelia COSEM`, col: '#' + hit.g.info.color.toString(16).padStart(6, '0') }; }
  const inf = INFO[hit.type] || { n: hit.type, g: '', d: '' }, m = SURF[hit.type] && LIB[hit.type];
  return { n: inf.n, g: inf.g, d: inf.d, tag: m ? 'MODEL · shape from its atomic structure' : 'MODEL · schematic', col: m ? css(m.col) : '',
    meta: m ? `PDB ${m.pdb} · ${m.mass_kda >= 1000 ? (m.mass_kda / 1000).toFixed(1) + ' MDa' : Math.round(m.mass_kda) + ' kDa'} · ${m.residues.toLocaleString()} residues · ${(typeCount[hit.type] || 1).toLocaleString()} in view` : '',
    link: m ? 'https://www.rcsb.org/structure/' + m.pdb : null };
}
function hitAt(cx, cy) {
  const nx = cx / W * 2 - 1, ny = -(cy / H * 2 - 1);
  if (cur3D === 'mol' && molReady) return pickMol(nx, ny);
  if (cur3D === 'em' && EX.value < 0.03) return pickOrg(nx, ny);
  return null;
}
let pm = null, down = null, dragged = false;
canvas.addEventListener('pointermove', (ev) => {
  if (down) { const dx = ev.clientX - down.x, dy = ev.clientY - down.y; if (Math.abs(dx) + Math.abs(dy) > 4) dragged = true;
    if (dragged && cur3D !== 'none' && ev.pointerType !== 'touch') { orbit.az = down.az - dx * 0.25; orbit.tilt = clamp(down.tilt - dy * 0.2, -70, 60); } }
  pm = { x: ev.clientX, y: ev.clientY, touch: ev.pointerType === 'touch' };
});
canvas.addEventListener('pointerdown', (ev) => { down = { x: ev.clientX, y: ev.clientY, az: orbit.az, tilt: orbit.tilt }; dragged = false; });
addEventListener('pointerup', (ev) => {
  if (down && !dragged && ev.target === canvas) { const h = hitAt(ev.clientX, ev.clientY), ds = describe(h);
    if (ds) { selMol = h.kind ? -1 : h.i; if (h.kind) showOrgHighlight(h); const p = $('inspect'); p.style.display = 'block';
      $('itag').textContent = ds.tag; $('itag').style.color = h.kind ? 'var(--real)' : 'var(--model)'; $('iname').textContent = ds.n; $('iname').style.color = ds.col || '';
      $('igene').textContent = ds.g; $('idesc').textContent = ds.d; $('imeta').textContent = ds.meta;
      $('ilink').style.display = ds.link ? 'inline' : 'none'; if (ds.link) $('ilink').href = ds.link; viewerShow(h); }
    else { selMol = -1; $('inspect').style.display = 'none'; } }
  down = null;
});
$('iclose').onclick = () => { $('inspect').style.display = 'none'; selMol = -1; };
function hover() {
  const tip = $('tip');
  if (!pm || pm.touch || down || cur3D === 'none') { tip.style.display = 'none'; if (cur3D !== 'em') showOrgHighlight(null); canvas.style.cursor = ''; return; }
  const h = hitAt(pm.x, pm.y), ds = describe(h);
  if (cur3D === 'em') showOrgHighlight(h);
  if (!ds) { tip.style.display = 'none'; canvas.style.cursor = 'grab'; return; }
  tip.style.display = 'block'; tip.innerHTML = `<b style="color:${ds.col || 'inherit'}">${ds.n}</b><span>${ds.g}</span>`;
  tip.style.transform = `translate(${Math.min(pm.x + 14, W - 250)}px, ${pm.y + 16}px)`; canvas.style.cursor = 'pointer';
}

// ───────────────────────── structure viewer: one molecule, alone, with its backbone ─────────────────────────
let iv = null, viewMode = 'both';
function viewerShow(hit) {
  const box = $('iviewBox'), m = hit && !hit.kind && SURF[hit.type] && LIB[hit.type];
  if (!hit || (!m && !hit.kind)) { box.style.display = 'none'; if (iv) iv.on = false; return; }
  box.style.display = 'block';
  if (!iv) { const c = $('iview'); iv = { r: new THREE.WebGLRenderer({ canvas: c, antialias: true, alpha: true }), scene: new THREE.Scene(), cam: new THREE.PerspectiveCamera(28, 1.5, 0.01, 5000), grp: new THREE.Group(), rx: 0.35, ry: 0, drag: null };
    iv.r.setPixelRatio(Math.min(devicePixelRatio, 2)); iv.scene.add(iv.grp, new THREE.HemisphereLight(0xffffff, 0x334455, 1.6)); const dl = new THREE.DirectionalLight(0xffffff, 1.4); dl.position.set(0.5, 0.8, 1); iv.scene.add(dl);
    c.addEventListener('pointerdown', (e) => { iv.drag = { x: e.clientX, y: e.clientY, rx: iv.rx, ry: iv.ry }; c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', (e) => { if (iv.drag) { iv.ry = iv.drag.ry + (e.clientX - iv.drag.x) * 0.012; iv.rx = clamp(iv.drag.rx + (e.clientY - iv.drag.y) * 0.012, -1.5, 1.5); } });
    c.addEventListener('pointerup', () => { iv.drag = null; });
    c.addEventListener('wheel', (e) => { e.preventDefault(); iv.dist = clamp(iv.dist * (1 + e.deltaY * 0.002), iv.rad * 0.6, iv.rad * 12); }, { passive: false });
  }
  for (const o of [...iv.grp.children]) { iv.grp.remove(o); if (o.userData.own) o.geometry.dispose(); o.material.dispose(); }
  iv.hit = hit; iv.on = true;
  if (m) {
    iv.rad = m.bound_nm;
    iv.surf = new THREE.Mesh(SURF[hit.type].hi, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, transparent: true, opacity: 0.3, depthWrite: false, side: THREE.DoubleSide }));
    iv.grp.add(iv.surf);
    // backbone: a line through consecutive C-alpha (or P) atoms — helices show as right-handed coils
    const tr = new Int16Array(surfBuf, m.trace.off, m.trace.chains.reduce((a, c) => a + c[0], 0) * 3), big = m.residues > 5000; let o = 0;
    iv.back = new THREE.Group(); iv.grp.add(iv.back); iv.back.userData.own = false; iv.back.material = { dispose() {} };
    m.trace.chains.forEach(([n, rna], ci) => {
      if (n < 4) { o += n; return; }
      const pts = []; for (let k = 0; k < n; k++) pts.push(new THREE.Vector3(tr[3 * (o + k)] / 100, tr[3 * (o + k) + 1] / 100, tr[3 * (o + k) + 2] / 100)); o += n;
      const hue = m.trace.chains.length > 1 ? (ci * 0.618) % 1 : null, cols = [];
      const colAt = (f) => new THREE.Color().setHSL(hue === null ? 0.66 - 0.66 * f : hue, 0.75, rna ? 0.6 : 0.5 + 0.18 * f);
      let geo;
      if (big) { geo = new THREE.BufferGeometry().setFromPoints(pts); for (let k = 0; k < n; k++) { const c = colAt(k / n); cols.push(c.r, c.g, c.b); } }
      else { geo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), n * 3, rna ? 0.16 : 0.1, 5, false); const pa = geo.attributes.position, per = 6; for (let k = 0; k < pa.count; k++) { const c = colAt(Math.floor(k / per) / (n * 3)); cols.push(c.r, c.g, c.b); } }
      geo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
      const obj = big ? new THREE.Line(geo, new THREE.LineBasicMaterial({ vertexColors: true })) : new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45 }));
      obj.userData.own = true; iv.back.add(obj);
    });
    $('vmodes').style.display = 'flex'; $('vnote').textContent = m.trace.chains.length > 1 ? `${m.trace.chains.length} chains · backbone coloured by chain` : 'backbone coloured blue (N-terminus) → red (C-terminus)';
  } else {
    const r = hit.r, g = new THREE.BufferGeometry(), src = hit.g.mesh.geometry;
    g.setAttribute('position', src.attributes.position); g.setAttribute('normal', src.attributes.normal); g.setIndex(src.index); g.setDrawRange(r.start * 3, r.count * 3);
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: hit.g.info.color, roughness: 0.55, side: THREE.DoubleSide })); mesh.userData.own = true;
    mesh.position.set(-(r.min[0] + r.max[0]) / 2, -(r.min[1] + r.max[1]) / 2, -(r.min[2] + r.max[2]) / 2);
    const holder = new THREE.Group(); holder.add(mesh); holder.material = { dispose() {} }; holder.userData.own = false; iv.grp.add(holder);
    iv.rad = Math.hypot(r.max[0] - r.min[0], r.max[1] - r.min[1], r.max[2] - r.min[2]) / 2; iv.surf = iv.back = null;
    $('vmodes').style.display = 'none'; $('vnote').textContent = 'this exact piece, as segmented from the electron microscopy';
  }
  iv.dist = iv.rad * 4.6; setViewMode(viewMode);
}
function setViewMode(v) { viewMode = v; if (iv && iv.surf) { iv.surf.visible = v !== 'back'; iv.surf.material.opacity = v === 'shape' ? 1 : 0.3; iv.surf.material.depthWrite = v === 'shape'; iv.back.visible = v !== 'shape'; }
  for (const b of $('vmodes').children) b.classList.toggle('on', b.dataset.v === v); }
for (const b of $('vmodes').children) b.onclick = () => setViewMode(b.dataset.v);
function viewerRender(dt) {
  if (!iv || !iv.on || $('inspect').style.display === 'none') return;
  const c = $('iview'), w = c.clientWidth, h = c.clientHeight; if (!w) return;
  if (iv.w !== w) { iv.w = w; iv.r.setSize(w, h, false); iv.cam.aspect = w / h; iv.cam.updateProjectionMatrix(); }
  if (!iv.drag) iv.ry += dt * 0.35;
  iv.grp.rotation.set(iv.rx, iv.ry, 0); iv.cam.position.set(0, 0, iv.dist); iv.cam.near = iv.dist / 100; iv.cam.far = iv.dist * 10; iv.cam.updateProjectionMatrix();
  iv.r.render(iv.scene, iv.cam);
}

// ───────────────────────── HUD: one line of text, a row of step dots ─────────────────────────
function fmtLen(nm) {
  if (nm >= 1e6) return (nm / 1e6).toFixed(nm >= 1e7 ? 0 : 1) + ' mm';
  if (nm >= 1000) return (nm / 1000).toFixed(nm >= 1e4 ? 0 : 1) + ' µm';
  return nm.toFixed(nm >= 10 ? 0 : 1) + ' nm';
}
let cardIdx = -1, stepIdx = -2, epIdx = -1, sparseOverride = null;
const fillCounts = (t) => t.replace('{mito}', (counts.mito_seg || 0).toLocaleString()).replace('{mt}', (counts['mt-out_seg'] || 0).toLocaleString())
  .replace('{endo}', (counts.endo_seg || 0).toLocaleString()).replace('{ves}', (counts.vesicle_seg || 0).toLocaleString()).replace('{con}', (counts.er_mito_contacts || 0).toLocaleString());
const curScene = () => { const c = CARDS[cardIdx]; return c && c.scene && SC ? SC.S[c.scene] : null; };
const stepOf = (sc, t) => { const ph = ((t % sc.period) + sc.period) % sc.period; let k = 0; while (k < sc.marks.length - 1 && ph >= sc.marks[k + 1]) k++; return k; };
function hud(S, s, t) {
  const widthNm = 10 ** S.lmv, e = S.e;
  $('fov').textContent = fmtLen(widthNm);
  const nmPerPx = widthNm / W, want = nmPerPx * Math.min(180, W * 0.25);
  const pow = 10 ** Math.floor(Math.log10(want)), nice = [1, 2, 5, 10].map((m) => m * pow).filter((v) => v <= want).pop();
  if (S.tilt * (1 - S.mol) < 8 && (S.mol < 0.05 || S.tilt < 8) && Math.abs(orbit.tilt) < 2) { $('scalebar').style.opacity = 1; $('sbar').style.width = (nice / nmPerPx) + 'px'; $('slabel').textContent = fmtLen(nice); }
  else $('scalebar').style.opacity = 0;
  const ci = CARDS.findIndex((c) => e >= c.e[0] && e < c.e[1]);
  if (ci !== cardIdx && ci >= 0) {
    cardIdx = ci; stepIdx = -2; const c = CARDS[ci];
    $('capT').textContent = c.t; $('popP').innerHTML = fillCounts(c.p); $('popPhys').textContent = c.phys || ''; $('popPhys').style.display = c.phys ? 'block' : 'none'; $('popSrc').textContent = c.src;
    $('dots').innerHTML = (c.steps || []).map((x, k) => `<button data-k="${k}">${k + 1}</button>`).join('');
    for (const b of $('dots').children) b.onclick = () => gotoStep(+b.dataset.k);
    $('cap').classList.toggle('mech', !!c.steps);
    const chip = $('chip'); chip.textContent = c.chip === 'real' ? 'REAL DATA' : 'MODEL'; chip.style.color = c.chip === 'real' ? 'var(--real)' : 'var(--model)';
    if (!c.steps) $('capL').innerHTML = fillCounts(c.c || '');
  }
  const c = CARDS[Math.max(0, ci)], sc = curScene();
  if (sc) { const si = stepOf(sc, t);
    if (si !== stepIdx) { stepIdx = si; $('capL').textContent = c.steps[si]; [...$('dots').children].forEach((b, k) => { b.className = k === si ? 'on' : k < si ? 'done' : ''; }); } }
  const local = clamp((e - c.e[0]) / (c.e[1] - c.e[0]));
  $('cap').style.opacity = e < 0.04 ? 0 : (ss(0, 0.08, local) * (1 - ss(0.95, 1, local)) + (e > NE - 0.02 ? 1 : 0));
  const ep = Math.min(NE - 1, Math.floor(e + 1e-6));
  if (ep !== epIdx) { epIdx = ep; zoomTo = 0; [...$('eps').children].forEach((b, k) => b.classList.toggle('on', k === ep)); $('pop').style.display = 'none'; }
  const show = S.mol > 0.5 && S.dim < 0.3;     // crowd meter belongs to the crowd episode
  $('meter').style.opacity = show ? 1 : 0; $('meter').style.pointerEvents = show ? 'auto' : 'none';
  if (show && molStats.vol) {
    const fill = MU.uFill.value, vol = molStats.vol - molStats.solVol + molStats.solVol * fill, frac = vol / boxVol, mass = (molStats.mass - molStats.solMass) + molStats.solMass * fill;
    $('mfrac').textContent = (frac * 100).toFixed(1) + '%'; $('mconc').textContent = Math.round(mass * 1000 / 6.022e23 / (boxVol * 1e-24));   // kDa→g ; nm³→L
    $('mbar').style.width = (frac / 0.4 * 100) + '%';
  }
  $('intro').style.opacity = 1 - ss(0.001, 0.008, s); $('intro').style.pointerEvents = s < 0.003 ? 'auto' : 'none';
  $('rail').style.opacity = $('tools').style.opacity = s < 0.002 ? 0 : 1;
  $('tPlay').textContent = running ? '❚❚' : '▶';
}

// ───────────────────────── controls: time, steps, tour, zoom ─────────────────────────
$('btnSparse').onclick = () => { sparseOverride = 0.04; $('btnSparse').classList.add('on'); $('btnReal').classList.remove('on'); };
$('btnReal').onclick = () => { sparseOverride = null; $('btnReal').classList.add('on'); $('btnSparse').classList.remove('on'); };
$('srcBtn').onclick = () => { $('credits').style.display = 'block'; };
$('closeCredits').onclick = () => { $('credits').style.display = 'none'; };
$('more').onclick = () => { const p = $('pop'); p.style.display = p.style.display === 'block' ? 'none' : 'block'; };
$('zIn').onclick = () => { zoomTo = clamp(zoomTo - 0.2, -0.5, 0.9); };
$('zOut').onclick = () => { zoomTo = clamp(zoomTo + 0.2, -0.5, 0.9); };
$('zFit').onclick = () => { zoomTo = 0; orbit.az = orbit.tilt = 0; };
if (CLEAN) document.body.classList.add('clean', 'capture'); if (KEEP_LBL) document.body.classList.add('keeplabels');

let target = 0, cur = 0, manual = false, tour = false, running = true, speed = 1, simT = 0, lastNow = performance.now();
const maxScroll = () => document.documentElement.scrollHeight - innerHeight;
const scrollS = () => clamp(scrollY / Math.max(1, maxScroll()));
function setTour(v) { tour = v; if (v) running = true; $('tour').textContent = v ? '❚❚ TOUR' : '▶ TOUR'; $('tour').classList.toggle('on', v); }
function goTo(e) { target = clamp(e / NE); scrollTo(0, target * maxScroll()); }
function gotoStep(k) {   // jump the shared clock to the start of step k of the current mechanism
  const sc = curScene(); if (!sc) return;
  const base = Math.floor(simT / sc.period) * sc.period;
  simT = k >= sc.marks.length ? base + sc.period + 0.002 : k < 0 ? Math.max(0, base - sc.period + sc.marks[sc.marks.length - 1]) + 0.002 : base + sc.marks[k] + 0.002;
}
addEventListener('scroll', () => { if (!tour) target = scrollS(); }, { passive: true });
addEventListener('wheel', (ev) => { if (ev.ctrlKey || ev.metaKey) { ev.preventDefault(); zoomTo = clamp(zoomTo + ev.deltaY * 0.004, -0.5, 0.9); } else if (tour) setTour(false); }, { passive: false });
addEventListener('touchmove', () => { if (tour) setTour(false); }, { passive: true });
addEventListener('keydown', (ev) => {
  const sc = curScene();
  if (ev.code === 'Space') { ev.preventDefault(); running = !running; }
  else if (ev.code === 'ArrowRight') { if (sc) gotoStep(stepOf(sc, simT) + 1); else goTo(Math.floor(cur * NE + 1e-6) + 1.2); }
  else if (ev.code === 'ArrowLeft') { if (sc) gotoStep(stepOf(sc, simT) - 1); else goTo(Math.max(0, Math.floor(cur * NE - 0.3))); }
  else if (ev.key === '+' || ev.key === '=') $('zIn').click(); else if (ev.key === '-') $('zOut').click();
});
$('tour').onclick = () => setTour(!tour);
$('introPlay').onclick = () => setTour(true);
$('tPlay').onclick = () => { running = !running; };
$('tNext').onclick = () => { const sc = curScene(); if (sc) gotoStep(stepOf(sc, simT) + 1); };
$('tPrev').onclick = () => { const sc = curScene(); if (sc) gotoStep(stepOf(sc, simT) - 1); };
$('tSpeed').onclick = () => { speed = speed === 1 ? 2 : speed === 2 ? 0.5 : 1; $('tSpeed').textContent = speed + '×'; };
EPISODES.forEach((ep, i) => { const b = document.createElement('button'); b.className = 'ep'; b.title = ep.title;
  b.innerHTML = `<b>${i + 1}</b><span>${ep.title}<small>${ep.sub}</small></span>`;
  b.onclick = () => goTo(i + (ep.scene ? 0.34 : i === 0 ? 0.3 : 0.25)); $('eps').appendChild(b); });

// sources: chips, not paragraphs
function buildSources() {
  const chip = (t, u, s) => `<a class="chip" href="${u}" target="_blank" rel="noopener">${t}${s ? `<small>${s}</small>` : ''}</a>`;
  let h = '';
  for (const grp of SOURCES) h += `<h3>${grp.k}</h3><div class="chips">${grp.items.map((i) => chip(i.t, i.u, i.s)).join('')}</div>`;
  h += `<h3>Structures · ${Object.keys(SURF).length} from the Protein Data Bank</h3><div class="chips">` + Object.values(LIB).filter((m) => m.pdb && m.col).map((m) =>
    `<a class="chip" href="https://www.rcsb.org/structure/${m.pdb}" target="_blank" rel="noopener"><i style="background:${css(m.col)}"></i>${(INFO[m.id] || {}).n || m.name}<small>${m.pdb}</small></a>`).join('') + '</div>';
  $('srcBody').innerHTML = h; $('repo').href = REPO; $('repo2').href = REPO;
}

function loop(now) {
  const dt = Math.min(0.1, (now - lastNow) / 1000); lastNow = now;
  if (!manual) {
    if (running) simT += dt * speed;
    if (tour) { const e = target * NE, ep = Math.min(NE - 1, Math.floor(e + 1e-6)); target = Math.min(1, (e + dt / EPISODES[ep].dur) / NE); scrollTo(0, target * maxScroll()); if (target >= 1) setTour(false); }
    cur += (target - cur) * (tour ? 0.2 : 0.08);
    render(cur, simT); hover(); viewerRender(dt);
  }
  requestAnimationFrame(loop);
}

// deterministic hook for video capture: SIM.set(progress, seconds)
window._dc = () => ({ puncta, emScene, emPlanes, renderer, mols, SC, ORG, KF, LIB, LAT });
window.SIM = { set(s, t) { manual = true; render(s, t); return true; }, setE(e, t) { manual = true; render(e / NE, t); return true; }, old: oldToS, NE,
  release() { manual = false; }, state: () => curS, go: goTo, sparse(v) { sparseOverride = v; },
  stats: () => ({ ...molStats, beadCount, triCount, boxVol, mols: mols.length, counts, types: typeCount, stormRms: SC && SC.S.storm && SC.S.storm.rms }) };

(async () => {
  // the landing page needs only the organelles; the molecular world streams in behind it
  try { await Promise.all([loadEM(), loadMeshes()]); }
  catch (e) { $('loading').textContent = 'LOAD ERROR: ' + e.message; console.error(e); return; }
  $('loading').style.opacity = 0; setTimeout(() => $('loading').remove(), 700);
  target = cur = scrollS();
  requestAnimationFrame(loop);
  try { await buildCrowd(); buildSources(); } catch (e) { console.error(e); $('capL').textContent = 'Could not load the molecular layer: ' + e.message; }
  window.SIM.ready = true;
})();
