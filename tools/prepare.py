"""Builds data/ for Swipe with Meaning from Detail Doors' published data.

Usage: python3 tools/prepare.py PATH_TO_DETAIL_DOORS_DATA
Reads works.json, clip_whole.bin, clip_whole_scale.bin, whole.bin.
Writes data/works.json (slimmed), data/clip.bin (int8, unit length),
data/color.bin (uint8 descriptors, unchanged) and data/hub.bin (uint8).
"""
import json, os, sys
import numpy as np

src = sys.argv[1]
out = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(src, "works.json")))
W = meta["works"]; n = len(W); D = meta["clip"]["dim"]; F = meta["feat"]
q = np.fromfile(os.path.join(src, "clip_whole.bin"), np.int8).reshape(n, D).astype(np.float32)
s = np.fromfile(os.path.join(src, "clip_whole_scale.bin"), np.float32)
v = q * s[:, None]
v /= np.linalg.norm(v, axis=1, keepdims=True)
# hubness: average similarity to a work's 20 nearest neighbours
sim = v @ v.T
np.fill_diagonal(sim, -1)
hub = np.sort(sim, axis=1)[:, -20:].mean(1)
hz = np.clip((hub - hub.min()) / (hub.max() - hub.min()) * 255, 0, 255).astype(np.uint8)
m = np.abs(v).max(1, keepdims=True)
np.round(v / m * 127).astype(np.int8).tofile(os.path.join(out, "clip.bin"))
col = np.fromfile(os.path.join(src, "whole.bin"), np.uint8).reshape(n, F)
col.tofile(os.path.join(out, "color.bin"))
hz.tofile(os.path.join(out, "hub.bin"))
slim = []
for w in W:
    slim.append({k: w[k] for k in ("id", "t", "a", "d", "y", "c", "m", "cl", "cm", "u", "w", "h") if k in w})
    slim[-1]["alt"] = (w.get("alt") or "")[:400]
json.dump({"built": meta["built"], "source": "Detail Doors data built " + meta["built"], "iiif": meta["iiif"],
           "dim": D, "feat": F, "grid": meta["grid"], "bins": meta["bins"], "works": slim},
          open(os.path.join(out, "works.json"), "w"), separators=(",", ":"))
print(n, "works;", "hub range", float(hub.min()), float(hub.max()))
