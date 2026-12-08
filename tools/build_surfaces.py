"""Turn each PDB entry into a real 3D shape for the renderer (instead of a handful of beads):

  hi / lo  molecular surfaces: Gaussian density of the residues, iso-contoured so the enclosed volume equals
           the molecule's real volume (mass x 1.21 A^3/Da), coloured per chain with an N->C shade along each chain.
  trace    the C-alpha (protein) / P (RNA) backbone of every chain, for the structure viewer (helices keep their handedness).
  lattice  rigid-body transforms measured from multi-subunit structures, so filaments are built with the true geometry:
           actin helix from 6DJO, the 13-protofilament microtubule lattice from 3J6F, kinesin's docked pose from 3J8Y.

Writes assets/surf.bin + assets/surf.json.   Run: tools/.venv/bin/python -I tools/build_surfaces.py
"""
import os, json, gzip, urllib.request
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "data", "pdb"); os.makedirs(RAW, exist_ok=True)

# id: (file, name, base colour, flags)
RNA_COL = (0.98, 0.55, 0.25)
MOLS = {
  "4UG0": ("4UG0.cif", "80S ribosome (human)", (0.97, 0.88, 0.72), ""),
  "5GJR": ("5GJR.cif", "26S proteasome (human)", (0.55, 0.78, 0.98), ""),
  "7LUM": ("7LUM.cif", "TRiC chaperonin (human)", (0.62, 0.90, 0.62), ""),
  "2CG9": ("2CG9-assembly1.cif", "Hsp90 chaperone (yeast)", (0.98, 0.68, 0.82), ""),
  "4C0S": ("4C0S.cif", "eEF1A2 elongation factor (rabbit)", (0.95, 0.72, 0.50), "one_chain"),
  "1HKB": ("1HKB.cif", "Hexokinase 1 (human)", (0.91, 0.36, 0.46), "one_chain"),
  "1IAT": ("1IAT-assembly1.cif", "Glucose-6-phosphate isomerase (human)", (0.94, 0.54, 0.29), ""),
  "4XYJ": ("4XYJ-assembly1.cif", "Phosphofructokinase-1, PFKP (human)", (0.95, 0.76, 0.31), ""),
  "4ALD": ("4ALD-assembly1.cif", "Aldolase A (human)", (0.72, 0.85, 0.35), ""),
  "1WYI": ("1WYI.cif", "Triosephosphate isomerase (human)", (0.37, 0.81, 0.54), ""),
  "1U8F": ("1U8F-assembly1.cif", "GAPDH (human)", (0.25, 0.78, 0.72), ""),
  "3C39": ("3C39.cif", "Phosphoglycerate kinase 1 (human)", (0.27, 0.70, 0.90), "one_chain"),
  "1YFK": ("1YFK-assembly1.cif", "Phosphoglycerate mutase 1 (human)", (0.36, 0.55, 0.94), ""),
  "3B97": ("3B97-assembly1.cif", "Enolase 1 (human)", (0.54, 0.49, 0.94), ""),
  "1T5A": ("1T5A-assembly1.cif", "Pyruvate kinase M2 (human)", (0.72, 0.47, 0.91), ""),
  "1I10": ("1I10-assembly1.cif", "Lactate dehydrogenase A (human)", (0.88, 0.44, 0.78), ""),
  "1CLL": ("1CLL.cif", "Calmodulin (human)", (0.98, 0.90, 0.45), ""),
  "1UBQ": ("1UBQ.cif", "Ubiquitin (human)", (0.98, 0.75, 0.40), ""),
  "1EHZ": ("1EHZ.cif", "tRNA-Phe (yeast)", (0.98, 0.45, 0.35), ""),
  "6DJO": ("6DJO.cif", "Actin protomer (from a filament)", (0.96, 0.50, 0.62), "one_chain"),
  "1EMA": ("1EMA.cif", "Green fluorescent protein", (0.35, 1.00, 0.45), ""),
}

def fetch(fn):
    p = os.path.join(RAW, fn)
    if not os.path.exists(p):
        url = f"https://files.rcsb.org/download/{fn}"
        try: data = urllib.request.urlopen(url, timeout=120).read()
        except Exception: data = gzip.decompress(urllib.request.urlopen(url + ".gz", timeout=120).read())
        open(p, "wb").write(data)
    return p

def parse(fn):
    """C-alpha / P atoms of model 1 -> dict of arrays: chain, entity, seq, rna, xyz (nm)."""
    cols, rows = [], []
    for line in open(fetch(fn), errors="ignore"):
        if line.startswith("_atom_site."): cols.append(line.strip().split(".", 1)[1])
        elif cols and (line.startswith("ATOM") or line.startswith("HETATM")): rows.append(line.split())
        elif cols and rows and line.startswith("#"): break
    ix = {c: i for i, c in enumerate(cols)}
    ch, en, sq, rna, xyz = [], [], [], [], []
    for r in rows:
        an = r[ix["label_atom_id"]].strip('"')
        if an not in ("CA", "P") or r[ix["label_comp_id"]] == "CA": continue
        if "pdbx_PDB_model_num" in ix and r[ix["pdbx_PDB_model_num"]] != "1": continue
        if "label_alt_id" in ix and r[ix["label_alt_id"]] not in (".", "?", "A"): continue
        try: s = int(r[ix.get("auth_seq_id", ix["label_seq_id"])])
        except ValueError: s = 0
        ch.append(r[ix.get("auth_asym_id", ix["label_asym_id"])]); en.append(r[ix["label_entity_id"]]); sq.append(s); rna.append(an == "P")
        xyz.append([float(r[ix["Cartn_x"]]) / 10, float(r[ix["Cartn_y"]]) / 10, float(r[ix["Cartn_z"]]) / 10])
    return dict(chain=np.array(ch), ent=np.array(en), seq=np.array(sq), rna=np.array(rna), xyz=np.array(xyz))

def sel(a, m): return {k: v[m] for k, v in a.items()}

# ---------- surfaces ----------
def density(xyz, w, vox, sig):
    pad = 3.2 * sig + 2 * vox; lo = xyz.min(0) - pad
    n = np.ceil((xyz.max(0) + pad - lo) / vox).astype(int) + 2
    g = np.zeros(n, np.float32); u = (xyz - lo) / vox; i0 = np.floor(u).astype(int); f = u - i0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wt = w * (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                np.add.at(g, (i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz), wt)
    return gaussian_filter(g, sig / vox), lo

def surface(a, mass, vox, sig, base, inflate=1.0):
    w = np.where(a["rna"], 3.0, 1.0)
    g, lo = density(a["xyz"], w, vox, sig)
    k = max(8, int(mass.sum() * 1.21e-3 * inflate / vox ** 3))            # voxels enclosing the real molecular volume
    lvl = np.partition(g.ravel(), -k)[-k]
    v, f, _, _ = marching_cubes(g, float(lvl))
    v = v * vox + lo
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() < 0: f = f[:, ::-1]   # outward-facing triangles
    # colour: one tint per chain, a gentle N->C shade along each chain, RNA in its own colour
    _, nn = cKDTree(a["xyz"]).query(v)
    uc, ci = np.unique(a["chain"], return_inverse=True)
    frac = np.zeros(len(ci))
    for c in range(len(uc)):
        m = ci == c; frac[m] = np.linspace(0, 1, m.sum())
    cv, fv = ci[nn], frac[nn]
    span = 0.30 if len(uc) <= 8 else 0.14   # big assemblies: calmer chain-to-chain contrast
    tint = (1.0 - span / 2 - 0.02) + span * ((cv * 0.61803) % 1.0) if len(uc) > 1 else np.full(len(v), 0.98)
    col = np.array(base)[None] * (tint * (0.90 + 0.16 * fv))[:, None]
    col += 0.05 * np.stack([np.sin(cv * 2.4), np.sin(cv * 2.4 + 2.1), np.sin(cv * 2.4 + 4.2)], 1) * (len(uc) > 1)
    r = a["rna"][nn]; col[r] = np.array(RNA_COL)[None] * (0.86 + 0.2 * ((cv[r] * 0.61803) % 1.0))[:, None]
    return v.astype(np.float32), f.astype(np.uint32), (np.clip(col, 0, 1) * 255).astype(np.uint8)

# ---------- rigid-body geometry ----------
def kabsch(P, Q):
    """R, t with Q ~= P @ R.T + t"""
    pc, qc = P.mean(0), Q.mean(0); H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc, float(np.sqrt((((P @ R.T + qc - R @ pc) - Q) ** 2).sum(1).mean()))
def fit(a, b):
    """superpose chain a onto chain b using residues they share"""
    ia = {s: i for i, s in enumerate(a["seq"])}; pr = [(ia[s], j) for j, s in enumerate(b["seq"]) if s in ia]
    i, j = np.array(pr).T; return kabsch(a["xyz"][i], b["xyz"][j])
def screw(R, t):
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    n = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); n /= np.linalg.norm(n)
    d = float(t @ n); c = np.linalg.lstsq(np.eye(3) - R, t - d * n, rcond=None)[0]; c -= (c @ n) * n
    return float(np.degrees(ang)), n, d, c
def quat(R):
    w = np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6: q = [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3; s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0, 0, 0, (R[k, j] - R[j, k]) / s]; q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s
    return [round(float(x), 6) for x in q]
def inv(R, t): return R.T, -R.T @ t
def recentre(R, t, c): return R, t + R @ c - c      # same transform expressed about origin c
rl = lambda v: [round(float(x), 4) for x in v]

blob, index = bytearray(), {"mol": {}, "lattice": {}}
def put(arr):
    while len(blob) % 4: blob.append(0)
    off = len(blob); blob.extend(np.ascontiguousarray(arr).tobytes()); return off

def emit(pid, name, a, base, pdb=None, extra=None):
    mass = np.where(a["rna"], 330.0, 110.0)
    span = float(np.linalg.norm(a["xyz"], axis=1).max())
    hv, hs = (0.2, 0.30) if mass.sum() < 2.5e5 else (0.3, 0.36) if mass.sum() < 1.2e6 else (0.42, 0.44)
    lv = max(0.5, span / (6.0 if mass.sum() < 3e5 else 12.0)); ls = lv * 0.85 + 0.12
    e = {"name": name, "pdb": pdb or pid, "mass_kda": round(float(mass.sum()) / 1000, 1), "residues": int(len(mass)),
         "volume_nm3": round(float(mass.sum()) * 1.21e-3, 1), "col": rl(base)}
    for tag, vox, sig, infl in (("hi", hv, hs, 1.0), ("lo", lv, ls, 1.12)):
        v, f, c = surface(a, mass, vox, sig, base, infl)
        e[tag] = {"v": put(v), "nv": len(v), "c": put(c), "f": put(f), "nf": len(f)}
        if tag == "hi": e["bound_nm"] = round(float(np.linalg.norm(v, axis=1).max()), 2)
    uc, first = np.unique(a["chain"], return_index=True); order = uc[np.argsort(first)]
    tr, lens = [], []
    for c in order:
        m = a["chain"] == c; tr.append(a["xyz"][m]); lens.append([int(m.sum()), int(a["rna"][m][0])])
    e["trace"] = {"off": put(np.round(np.concatenate(tr) * 100).astype(np.int16)), "chains": lens}
    if extra: e.update(extra)
    index["mol"][pid] = e
    print(f"{pid:5} {name[:34]:34} res={len(mass):6} hi={e['hi']['nf']:7} tris  lo={e['lo']['nf']:5} tris  R={e['bound_nm']:5.1f} nm")

def centre(a):
    m = np.where(a["rna"], 330.0, 110.0); c = (a["xyz"] * m[:, None]).sum(0) / m.sum()
    b = dict(a); b["xyz"] = a["xyz"] - c; return b, c

# ---------- library molecules ----------
for pid, (fn, name, base, flag) in MOLS.items():
    a = parse(fn)
    if flag == "one_chain": a = sel(a, a["chain"] == a["chain"][0])
    b, ctr = centre(a)
    extra = None
    if pid == "6DJO":   # actin helix: transform from one protomer to the next, measured between chains of the filament
        full = parse(fn); chains = list(dict.fromkeys(full["chain"])); A = sel(full, full["chain"] == chains[0]); best = None
        for c in chains[1:]:
            R, t, rms = fit(A, sel(full, full["chain"] == c)); ang, n, d, cpt = screw(R, t)
            if 2.4 < abs(d) < 3.1 and (best is None or rms < best[2]): best = (R, t, rms, ang, n, d, cpt)
        R, t, rms, ang, n, d, cpt = best
        # barbed end = subdomains 1/3 (C-terminus); pointed end = the DNase-I loop (residues 40-50) of subdomain 2
        barbed = A["xyz"][A["seq"] >= 350].mean(0) - A["xyz"][(A["seq"] >= 40) & (A["seq"] <= 50)].mean(0)
        if np.sign(barbed @ n) != np.sign(d): R, t = inv(R, t); ang, n, d, cpt = screw(R, t)
        if d < 0: n, d = -n, -d
        R, t = recentre(R, t, ctr)
        extra = {"helix": {"q": quat(R), "t": rl(t), "axis": rl(n), "point": rl(cpt - ctr), "rise": round(d, 3), "twist": round(ang, 2), "rms": round(rms, 3)}}
        print(f"   actin helix: rise {d:.3f} nm, twist {ang:.2f} deg toward the barbed end (fit rms {rms*10:.2f} A)")
    emit(pid, name, b, base, extra=extra)

# ---------- microtubule lattice (3J6F) + kinesin's docked pose (3J8Y) ----------
mt = parse("3J6F.cif"); kn = parse("3J8Y.cif")
alpha = [c for c in dict.fromkeys(mt["chain"]) if mt["ent"][mt["chain"] == c][0] == "1"]
beta = [c for c in dict.fromkeys(mt["chain"]) if mt["ent"][mt["chain"] == c][0] == "2"]
cen = {c: mt["xyz"][mt["chain"] == c].mean(0) for c in alpha + beta}
mid = np.mean([cen[c] for c in alpha], 0); ref = min(alpha, key=lambda c: np.linalg.norm(cen[c] - mid))
Aref = sel(mt, mt["chain"] == ref); lat = lon = None
for c in alpha:
    if c == ref: continue
    R, t, rms = fit(Aref, sel(mt, mt["chain"] == c)); ang, n, d, cpt = screw(R, t); step = np.linalg.norm(cen[c] - cen[ref])
    if ang < 3 and 7.5 < step < 9 and lon is None: lon = (R, t)
    if 20 < ang < 35 and step < 6.5 and lat is None: lat = (R, t, ang, n, d, cpt)
R, t, ang, n, d, cpt = lat
# the dimer kinesin sits on: superpose 3J8Y's alpha-tubulin on the reference alpha, see which beta its beta lands on
ka, kb, kk = (sel(kn, kn["ent"] == e) for e in ("2", "3", "1"))
Rk, tk, rk = fit(ka, Aref); kbx = kb["xyz"] @ Rk.T + tk
partner = min(beta, key=lambda c: np.linalg.norm(cen[c] - kbx.mean(0)))
unit = sel(mt, (mt["chain"] == ref) | (mt["chain"] == partner)); ub, uctr = centre(unit)
plus = cen[partner] - cen[ref]; sense = 1.0
if plus @ n < 0: n, d, sense = -n, -d, -1.0  # axis points to the plus end (beta-tubulin end of the dimer)
Rl, tl = lon
if tl @ n < 0: Rl, tl = inv(Rl, tl)
radius = float(np.linalg.norm((uctr - cpt) - ((uctr - cpt) @ n) * n))
Rlon, tlon = recentre(Rl, tl, uctr); rep = float(np.linalg.norm(tl))
# 3J6F is a 14-protofilament tube (25.7 deg per protofilament). Cells build 13: keep the measured subunit pose and lateral
# spacing, close the tube with 13 (27.69 deg), 3-start helix => 1.5 dimers of rise per turn.
pfm = int(round(360 / ang)); NPF = 13
r13 = radius * np.sin(np.pi / pfm) / np.sin(np.pi / NPF)
pperp = (cpt - uctr) - ((cpt - uctr) @ n) * n; p13 = pperp * (r13 / radius)
th = sense * np.radians(360 / NPF); K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
Rlat = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
rise13 = np.sign(d) * 1.5 * rep / NPF
tlat = p13 - Rlat @ p13 + n * rise13
print(f"   measured tube has {pfm} protofilaments, radius {radius:.2f} nm -> rebuilt with {NPF}: radius {r13:.2f} nm, {rise13:+.3f} nm per protofilament")
cpt, radius_m, radius = uctr + p13, radius, float(r13)
print(f"   microtubule: protofilament step {ang:.2f} deg (x13 = {ang*13:.1f}), {d if d*1 else 0:.3f} nm axial per protofilament, dimer repeat {np.linalg.norm(tl):.3f} nm, radius {radius:.2f} nm; kinesin tubulin fit rms {rk*10:.2f} A, beta offset {np.linalg.norm(cen[partner]-kbx.mean(0))*10:.2f} A")
emit("TUB", "αβ-tubulin dimer (in a microtubule)", ub, (0.66, 0.86, 0.98), pdb="3J6F")
kx = kk["xyz"] @ Rk.T + tk - uctr; dock = kx.mean(0); kin = dict(kk); kin["xyz"] = kx - dock
emit("KIN", "Kinesin-1 motor domain (human KIF5B, ATP state)", kin, (1.0, 0.82, 0.18), pdb="3J8Y")
r_dock = float(np.linalg.norm((dock + uctr - cpt) - ((dock + uctr - cpt) @ n) * n))
index["lattice"]["mt"] = {"axis": rl(n), "point": rl(cpt - uctr - ((cpt - uctr) @ n) * n), "radius": round(radius, 3), "pf": NPF, "measured_pf": pfm, "measured_radius": round(radius_m, 3),
    "lat": {"q": quat(Rlat), "t": rl(tlat)}, "lon": {"q": quat(Rlon), "t": rl(tlon)}, "repeat": round(float(np.linalg.norm(tl)), 3),
    "dock": rl(dock), "dock_radius": round(r_dock, 2)}
print(f"   kinesin docks {r_dock:.2f} nm from the axis (tubulin centre at {radius:.2f} nm)")

out = os.path.join(ROOT, "assets")
open(os.path.join(out, "surf.bin"), "wb").write(bytes(blob))
json.dump(index, open(os.path.join(out, "surf.json"), "w"), separators=(",", ":"))
print("wrote surf.bin", len(blob) // 1024, "KB;", sum(e["hi"]["nf"] for e in index["mol"].values()), "hi tris,", sum(e["lo"]["nf"] for e in index["mol"].values()), "lo tris")
