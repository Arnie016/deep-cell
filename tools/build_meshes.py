"""Fetch the coarsest LOD of Janelia's real organelle meshes for jrc_hela-2 (neuroglancer_multilod_draco)
and write compact binary meshes (float32 nm positions, uint32 indices) for the site.
Spec: neuroglancer src/datasource/precomputed/meshes.md (multi-resolution format)."""
import os, re, sys, json, struct, time, base64, urllib.request, urllib.parse, concurrent.futures as cf
import numpy as np, DracoPy

H = "https://janelia-cosem-datasets.s3.amazonaws.com"
PFX = "jrc_hela-2/neuroglancer/mesh"
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "meshes"); os.makedirs(OUT, exist_ok=True)
SCALE = np.array([4.0, 4.0, 5.24])  # info.transform diag (model voxel -> nm), x,y,z

def get(url, rng=None):
    req = urllib.request.Request(url)
    if rng: req.add_header("Range", f"bytes={rng[0]}-{rng[1]-1}")
    for attempt in range(6):  # S3 resets connections under load: retry with backoff
        try: return urllib.request.urlopen(req, timeout=120).read()
        except Exception:
            if attempt == 5: raise
            time.sleep(0.5 * 2 ** attempt)

def list_ids(kind):
    ids, token = [], None
    while True:
        q = f"{H}/?list-type=2&prefix={PFX}/{kind}/" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        x = get(q).decode()
        ids += [k.split("/")[-1][:-6] for k in re.findall(r"<Key>([^<]*\.index)</Key>", x)]
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", x)
        if not m: break
        token = m.group(1)
    return ids

def manifest(kind, sid):
    b = get(f"{H}/{PFX}/{kind}/{sid}.index"); o = 0
    f = lambda n, t: (struct.unpack_from(f"<{n}{t}", b, o), o + 4 * n)
    chunk, o = f(3, "f"); origin, o = f(3, "f"); (nl,), o = f(1, "I")
    scales, o = f(nl, "f"); voff, o = f(nl * 3, "f"); nfr, o = f(nl, "I")
    lods = []
    for l in range(nl):
        n = nfr[l]
        pos = np.frombuffer(b, "<u4", n * 3, o).reshape(3, n).T; o += 12 * n
        sizes = np.frombuffer(b, "<u4", n, o); o += 4 * n
        lods.append((pos, sizes))
    return dict(chunk=np.array(chunk), origin=np.array(origin), voff=np.array(voff).reshape(nl, 3), lods=lods)

DROP = {"mito_seg": 1, "nucleus_seg": 1, "er_seg": 0, "golgi_seg": 1, "pm_seg": 0, "mt-out_seg": 0, "vesicle_seg": 0, "endo_seg": 0}

def coarse_mesh(kind, sid, bits=10):
    m = manifest(kind, sid); L = max(0, len(m["lods"]) - 1 - DROP.get(kind, 0))
    start = int(sum(int(s.sum()) for _, s in m["lods"][:L]))
    pos, sizes = m["lods"][L]
    if sizes.sum() == 0: return None
    blob = get(f"{H}/{PFX}/{kind}/{sid}", (start, start + int(sizes.sum())))
    V, F, o, nv = [], [], 0, 0
    for p, s in zip(pos, sizes):
        s = int(s)
        if s == 0: continue
        d = DracoPy.decode(blob[o:o + s]); o += s
        q = np.asarray(d.points, np.float64)
        if len(q) == 0: continue
        model = m["origin"] + m["voff"][L] + m["chunk"] * (2 ** L) * (p + q / (2 ** bits - 1))
        V.append(model * SCALE); F.append(np.asarray(d.faces, np.int64) + nv); nv += len(q)
    if not V: return None
    return np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.uint32)

def run(kind, ids=None, limit=None):
    ids = ids or list_ids(kind)
    if limit: ids = ids[:limit]
    res = {}
    def job(sid):
        try: return sid, coarse_mesh(kind, sid)
        except Exception as e: return sid, repr(e)
    with cf.ThreadPoolExecutor(12) as ex:
        for sid, r in ex.map(job, ids):
            if isinstance(r, tuple): res[sid] = r
            elif r: print(kind, sid, "ERR", r[:120])
    return res

if __name__ == "__main__":
    index = {}
    for kind in sys.argv[1:]:
        meshes = run(kind)
        # pack all segments of one kind into a single binary: [nseg][per seg: nv, nf, V(float32), F(uint32)]
        parts, meta = [], []
        for sid, (V, F) in sorted(meshes.items(), key=lambda kv: -len(kv[1][1])):
            meta.append({"id": sid, "nv": len(V), "nf": len(F), "min": V.min(0).round(0).tolist(), "max": V.max(0).round(0).tolist()})
            parts += [V.tobytes(), F.tobytes()]
        raw = b"".join(parts)
        open(os.path.join(OUT, f"{kind}.bin"), "wb").write(raw)
        json.dump({"b64": base64.b64encode(raw).decode()}, open(os.path.join(OUT, f"{kind}.b64.json"), "w"))
        index[kind] = meta
        p = os.path.join(OUT, "index.json")  # write after every kind so a stopped run keeps what finished
        old = json.load(open(p)) if os.path.exists(p) else {}
        old.update(index); json.dump(old, open(p, "w"))
        tot = sum(x["nf"] for x in meta)
        print(f"{kind}: {len(meta)} segments, {tot} triangles, {os.path.getsize(os.path.join(OUT, kind + '.bin'))//1024} KB")
    p = os.path.join(OUT, "index.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(index); json.dump(old, open(p, "w"))
