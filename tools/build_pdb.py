"""Coarse-grain real PDB structures into bead models (nm) for the crowded-cytoplasm renderer.
Each bead stands for a cluster of residues/nucleotides; bead volume is set from mass so the
summed volume ~ the molecule's real volume (protein ~1.21 A^3/Da)."""
import os, gzip, json, urllib.request
import numpy as np
from sklearn.cluster import KMeans

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "pdb"); os.makedirs(RAW, exist_ok=True)
OUT = os.path.join(ROOT, "assets", "molecules.json")

# id, file (assembly or entry), display name, beads, notes (verified titles via RCSB API)
MOLS = [
  ("4UG0", "4UG0.cif", "80S ribosome (human)", 360, "rna"),
  ("5GJR", "5GJR.cif", "26S proteasome (human)", 200, ""),
  ("7LUM", "7LUM.cif", "TRiC chaperonin (human)", 150, ""),
  ("2CG9", "2CG9-assembly1.cif", "Hsp90 chaperone (yeast)", 40, ""),
  ("1U8F", "1U8F-assembly1.cif", "GAPDH (human)", 36, ""),
  ("3B97", "3B97-assembly1.cif", "Enolase 1 (human)", 28, ""),
  ("1T5A", "1T5A-assembly1.cif", "Pyruvate kinase M2 (human)", 44, ""),
  ("4ALD", "4ALD-assembly1.cif", "Aldolase A (human)", 34, ""),
  ("1CLL", "1CLL.cif", "Calmodulin (human)", 6, ""),
  ("1UBQ", "1UBQ.cif", "Ubiquitin (human)", 3, ""),
  ("1EHZ", "1EHZ.cif", "tRNA-Phe (yeast)", 8, "rna"),
  ("6DJO", "6DJO.cif", "Actin protomer (F-actin)", 8, "one_chain"),
  ("1JFF", "1JFF.cif", "alpha/beta tubulin dimer", 12, ""),
  ("3KIN", "3KIN.cif", "Kinesin-1 motor dimer (rat)", 16, ""),
  # v2 additions (titles verified via RCSB API 2026-12-09)
  ("4C0S", "4C0S.cif", "eEF1A2 elongation factor (rabbit)", 6, "one_chain"),
  ("1HKB", "1HKB.cif", "Hexokinase 1 (human)", 12, "one_chain"),
  ("1IAT", "1IAT-assembly1.cif", "Glucose-6-phosphate isomerase (human)", 14, ""),
  ("4XYJ", "4XYJ-assembly1.cif", "Phosphofructokinase-1, PFKP (human)", 40, ""),
  ("1WYI", "1WYI.cif", "Triosephosphate isomerase (human)", 8, ""),
  ("3C39", "3C39.cif", "Phosphoglycerate kinase 1 (human)", 6, "one_chain"),
  ("1YFK", "1YFK-assembly1.cif", "Phosphoglycerate mutase 1 (human)", 8, ""),
  ("1I10", "1I10-assembly1.cif", "Lactate dehydrogenase A (human)", 30, ""),
  ("1EMA", "1EMA.cif", "Green fluorescent protein", 5, ""),
]

def fetch(fn):
    p = os.path.join(RAW, fn)
    if not os.path.exists(p):
        url = f"https://files.rcsb.org/download/{fn}"
        try:
            data = urllib.request.urlopen(url, timeout=120).read()
        except Exception:
            data = gzip.decompress(urllib.request.urlopen(url + ".gz", timeout=120).read())
        open(p, "wb").write(data)
    return p

def atoms(path):
    """Yield (chain, atom_name, element, xyz, is_rna) for CA / P atoms of model 1."""
    cols, rows, in_loop = [], [], False
    for line in open(path, errors="ignore"):
        if line.startswith("_atom_site."):
            cols.append(line.strip().split(".", 1)[1]); in_loop = True; continue
        if in_loop and cols and (line.startswith("ATOM") or line.startswith("HETATM")):
            rows.append(line.split())
        elif in_loop and cols and rows and line.startswith("#"):
            break
    ix = {c: i for i, c in enumerate(cols)}
    out = []
    model_key = "pdbx_PDB_model_num"
    chain_key = "pdbx_PDB_model_num"
    for r in rows:
        if r[0] != "ATOM": continue
        if model_key in ix and r[ix[model_key]] != "1": continue
        name = r[ix["label_atom_id"]].strip('"')
        if name not in ("CA", "P"): continue
        out.append((r[ix.get("auth_asym_id", ix["label_asym_id"])], name,
                    [float(r[ix["Cartn_x"]]), float(r[ix["Cartn_y"]]), float(r[ix["Cartn_z"]])]))
    return out

res = []
for pid, fn, name, k, note in MOLS:
    a = atoms(fetch(fn))
    if note == "one_chain":
        c0 = a[0][0]; a = [t for t in a if t[0] == c0]
    xyz = np.array([t[2] for t in a]) / 10.0           # A -> nm
    is_rna = np.array([t[1] == "P" for t in a])
    mass_da = np.where(is_rna, 330.0, 110.0)             # per nucleotide / residue
    ctr = (xyz * mass_da[:, None]).sum(0) / mass_da.sum(); xyz -= ctr
    k = min(k, len(xyz))
    km = KMeans(n_clusters=k, n_init=3, random_state=1).fit(xyz)
    beads = []
    for c in range(k):
        m = km.labels_ == c
        vol_nm3 = (mass_da[m].sum() * 1.21) / 1000.0     # A^3 -> nm^3
        r = (3 * vol_nm3 / (4 * np.pi)) ** (1 / 3) * 1.18  # slight inflation for overlap
        rna_frac = is_rna[m].mean()
        beads.append([*np.round(km.cluster_centers_[c], 3).tolist(), round(float(r), 3), int(rna_frac > 0.5)])
    B = np.array(beads)
    bound = float(np.max(np.linalg.norm(B[:, :3], axis=1) + B[:, 3]))
    total_mass = float(mass_da.sum())
    res.append({"pdb": pid, "name": name, "beads": beads, "bound_nm": round(bound, 2),
                "mass_kda": round(total_mass / 1000, 1), "residues": int(len(xyz)),
                "volume_nm3": round(total_mass * 1.21 / 1000, 1)})
    print(f"{pid:5} {name:32} residues={len(xyz):6} beads={k:4} R={bound:5.1f} nm mass={total_mass/1e3:7.0f} kDa")

json.dump(res, open(OUT, "w"), separators=(",", ":"))
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")

# ── v2: principal axes for the two barrel machines, so scenes can dock substrates at the right end ──
def annotate_axes(path=OUT):
    lib = json.load(open(path))
    for m in lib:
        if m["pdb"] not in ("5GJR", "7LUM"): continue
        B = np.array(m["beads"]); X = B[:, :3]; w = B[:, 3] ** 3
        C = (X * w[:, None]).T @ X / w.sum()
        ev, V = np.linalg.eigh(C)
        if m["pdb"] == "5GJR":   # proteasome: long axis = largest eigenvalue
            ax = V[:, 2]
        else:                    # TRiC is nearly spherical (eigenvalues within 5%), so find the barrel axis as the
            Xc = X - (X * w[:, None]).sum(0) / w.sum()   # direction of the widest empty channel through the centre
            n = 6000; k = np.arange(n) + 0.5; zc = 1 - k / n; rr = np.sqrt(1 - zc * zc); th = k * 2.399963
            D = np.stack([rr * np.cos(th), rr * np.sin(th), zc], 1)            # hemisphere of candidate axes
            pr_ = Xc @ D.T; rad = np.sqrt(np.maximum((Xc ** 2).sum(1)[:, None] - pr_ ** 2, 0)) - B[:, 3:4]
            ax = D[int(np.argmax(rad.min(0)))]
            old = m.get("axis")
            if old is not None and np.dot(ax, old) < 0: ax = -ax              # keep the published orientation stable
        pr = X @ ax
        m["axis"] = np.round(ax, 4).tolist(); m["ext"] = [round(float(pr.min()), 2), round(float(pr.max()), 2)]
        print(m["pdb"], "eig", np.round(ev, 1), "axis", m["axis"], "ext", m["ext"])
        if m["pdb"] == "5GJR":
            for a in np.arange(np.floor(pr.min()), pr.max(), 3.0):
                s = (pr >= a) & (pr < a + 3)
                if s.any():
                    rad = np.linalg.norm(X[s] - np.outer(pr[s], ax), axis=1)
                    print(f"   slab {a:6.1f}  beads {int(s.sum()):3d}  mean r {rad.mean():4.1f}  max r {rad.max():4.1f}")
    json.dump(lib, open(path, "w"), separators=(",", ":"))
annotate_axes()
