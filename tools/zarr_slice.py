"""Minimal anonymous reader for the Janelia OpenOrganelle jrc_hela-2 zarr (no zarr lib needed).
Axes are (z, y, x). Missing chunks = fill_value."""
import json, urllib.request, urllib.error, concurrent.futures as cf
import numpy as np, numcodecs

BASE = "https://janelia-cosem-datasets.s3.amazonaws.com/jrc_hela-2/jrc_hela-2.zarr/recon-1/em/fibsem-uint8"
_meta = {}

def meta(level):
    if level not in _meta:
        _meta[level] = json.load(urllib.request.urlopen(f"{BASE}/s{level}/.zarray"))
    return _meta[level]

def _chunk(level, cz, cy, cx):
    m = meta(level)
    url = f"{BASE}/s{level}/{cz}/{cy}/{cx}"
    try:
        raw = urllib.request.urlopen(url, timeout=60).read()
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return np.full(m["chunks"], m["fill_value"], np.uint8)
        raise
    codec = numcodecs.get_codec(m["compressor"])
    return np.frombuffer(codec.decode(raw), np.uint8).reshape(m["chunks"])

def region(level, z0, z1, y0, y1, x0, x1):
    """Return array [z0:z1, y0:y1, x0:x1] at the given level."""
    m = meta(level); cs = m["chunks"]; sh = m["shape"]
    z1, y1, x1 = min(z1, sh[0]), min(y1, sh[1]), min(x1, sh[2])
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
    keys = [(cz, cy, cx)
            for cz in range(z0 // cs[0], (z1 - 1) // cs[0] + 1)
            for cy in range(y0 // cs[1], (y1 - 1) // cs[1] + 1)
            for cx in range(x0 // cs[2], (x1 - 1) // cs[2] + 1)]
    with cf.ThreadPoolExecutor(24) as ex:
        for k, arr in zip(keys, ex.map(lambda k: _chunk(level, *k), keys)):
            cz, cy, cx = k
            gz, gy, gx = cz * cs[0], cy * cs[1], cx * cs[2]
            sz = slice(max(z0, gz), min(z1, gz + cs[0]))
            sy = slice(max(y0, gy), min(y1, gy + cs[1]))
            sx = slice(max(x0, gx), min(x1, gx + cs[2]))
            out[sz.start - z0:sz.stop - z0, sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0] = \
                arr[sz.start - gz:sz.stop - gz, sy.start - gy:sy.stop - gy, sx.start - gx:sx.stop - gx]
    return out
