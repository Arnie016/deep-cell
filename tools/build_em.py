"""Build the nested real-EM zoom pyramid for the site from Janelia jrc_hela-2 (CC BY 4.0).
All levels are XZ slices at the same physical y-plane, so the crops register exactly.
Writes assets/em/L*.jpg and assets/em/manifest.json (bounding boxes in nm)."""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from PIL import Image
import zarr_slice as Z

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "em")
os.makedirs(OUT, exist_ok=True)
Y_NM = 3200.0                      # y-plane (nm) shared by every level
SC = {0: (5.24, 4.0, 4.0), 1: (10.48, 8.0, 8.0), 3: (41.92, 32.0, 32.0)}  # z,y,x nm/voxel

def grab(level, xc_nm, zc_nm, w_nm, h_nm, out_px, name, destripe=False):
    sz, sy, sx = SC[level]
    x0, x1 = int((xc_nm - w_nm / 2) / sx), int((xc_nm + w_nm / 2) / sx)
    z0, z1 = int((zc_nm - h_nm / 2) / sz), int((zc_nm + h_nm / 2) / sz)
    m = Z.meta(level)["shape"]
    x0, z0 = max(0, x0), max(0, z0); x1, z1 = min(m[2], x1), min(m[0], z1)
    y = int(Y_NM / sy)
    v = Z.region(level, z0, z1, y, y + 1, x0, x1)[:, 0, :].astype(np.float32)
    if destripe:   # remove FIB milling stripes (row-wise background)
        v = v - np.median(v, axis=1, keepdims=True) + np.median(v)
    lo, hi = np.percentile(v, [0.4, 99.7])
    v = np.clip((v - lo) / (hi - lo), 0, 1) ** 0.95
    bx = [x0 * sx, x1 * sx]; bz = [z0 * sz, z1 * sz]
    w = bx[1] - bx[0]; h = bz[1] - bz[0]
    px_w = out_px; px_h = int(round(out_px * h / w))   # resample to square nm pixels (z anisotropy)
    Image.fromarray((v * 255).astype(np.uint8)).resize((px_w, px_h), Image.LANCZOS) \
        .save(os.path.join(OUT, name + ".jpg"), quality=88)
    print(name, (px_w, px_h), "x nm", bx, "z nm", bz)
    return {"file": f"assets/em/{name}.jpg", "x": bx, "z": bz, "level": f"s{level}",
            "nm_per_px_src": [sx, sz]}

levels = []
levels.append(grab(3, 24000, 16700, 48000, 33400, 2048, "L0_cell", destripe=True))
levels.append(grab(1, 12160, 16640, 12288, 12288, 1536, "L1_cytoplasm"))
# s0 4 nm crop centred on a mitochondrion-rich patch picked from L1
levels.append(grab(0, 11656, 15542, 4096, 4096, 1024, "L2_mito"))
levels.append(grab(0, 11656, 15542, 1024, 1024, 256, "L3_detail"))

json.dump({"dataset": "jrc_hela-2 (Janelia OpenOrganelle, CC BY 4.0)", "y_nm": Y_NM,
           "levels": levels}, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
