import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RES, exist_ok=True)
def save_json(name, obj):
    with open(os.path.join(RES, name), "w") as f: json.dump(obj, f, indent=1, default=float)
def load_json(name):
    with open(os.path.join(RES, name)) as f: return json.load(f)
def killlaw(p=None):
    from cokill import Params
    from cokill.branching import KillLaw
    p = p or Params()
    return KillLaw.build(p, cache=os.path.join(RES, "killlaw_default.npz" if p == Params() else "killlaw_tmp.npz"))
def killtable(p=None):
    from cokill import Params
    from cokill.engset import KillTable
    p = p or Params()
    return KillTable.build(p, cache=os.path.join(RES, "killtable_default.npz"))
def kappatable(p=None):
    """Kill table of the asymptotic kill rate (the b -> 0 closure used when division is switched off)."""
    from cokill import Params
    from cokill.engset import KillTable
    p = p or Params()
    return KillTable.build_kappa(p, cache=os.path.join(RES, "kappatable_default.npz"))
