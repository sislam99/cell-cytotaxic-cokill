"""Shared helpers: paths, JSON I/O with numpy support, and compute-if-missing caching."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results"); CACHE = os.path.join(RES, "abm_cache")
OUTDIR = os.path.join(ROOT, "output")
os.makedirs(RES, exist_ok=True); os.makedirs(CACHE, exist_ok=True); os.makedirs(OUTDIR, exist_ok=True)

def _ser(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o).__name__)

def save_json(name, obj):
    with open(os.path.join(RES, name), "w") as f: json.dump(obj, f, indent=1, default=_ser)

def load_json(name, folder=None):
    with open(os.path.join(folder or RES, name)) as f: return json.load(f)

def exists(name): return os.path.exists(os.path.join(RES, name))

def sets():
    """The two literature-anchored parameter sets at the production grid (dD = 0.25)."""
    from cokill import literature as lit
    return {"P": lit.set_P().with_(dD=0.25), "W": lit.set_W(dD=0.25)}
