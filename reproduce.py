#!/usr/bin/env python3
"""Reproduce all results.   python reproduce.py <command> [--force]
  test      run the unit tests (about 30 s; compiles the C agent model)
  abm       run the agent-model simulations; results go to results/abm_cache (about 45 min)
  data      analytic and numerical results in results/ (about 10 min; run abm first)
  figures   number macros, supplementary tables and Figures 1-5, S1 in output/ (about 1 min)
  all       abm, data, figures
  list      show the agent-model jobs
Results already in results/ are reused; --force recomputes them."""
import os, sys, glob, shutil, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.join(HERE, "scripts"); EX = os.path.join(HERE, "abm_experiments")
RES = os.path.join(HERE, "results"); CACHE = os.path.join(RES, "abm_cache")
FORCE = "--force" in sys.argv; cmd = [a for a in sys.argv[1:] if not a.startswith("--")] or ["help"]
def run(script, *args, cwd=SC):
    t = time.time(); print(f"  $ python {script} {' '.join(args)}", flush=True); subprocess.check_call([sys.executable, script, *args], cwd=cwd); print(f"    {time.time()-t:.0f} s")
SWEEPS = [("0.03", "300", "24", "40,50,60,70,80,90,100,110,120,130,140"), ("0.015", "300", "20", "90,100,110,120,130,140,150,160,170"), ("0.03", "500", "20", "70,80,90,100,110,120,130,140,150"),
          ("0.06", "300", "20", "35,40,45,50,55,60,65,70,80"), ("0.03", "150", "20", "30,35,40,45,50,55,60,70,80")]
REFINE = [("0.03", "300", "30", "74,76,78,80,82,84"), ("0.015", "300", "30", "116,120,124,128,132"), ("0.03", "500", "30", "94,97,100,103,106"), ("0.06", "300", "30", "50,52,54,56,58,60"), ("0.03", "150", "30", "48,50,52,54,56")]
DT = {"abm_Erefine_a0.03_T300_dt0.5.json": ["0.03", "300", "30", "74,76,78,80,82,84,86,88,90,92", "0.5", "16000", "1100"],
      "abm_Erefine_a0.03_T300_dt0.25.json": ["0.03", "300", "24", "84,88,92,96,100", "0.25", "16000", "1100"],
      "abm_Erefine_a0.03_T300_dt0.125.json": ["0.03", "300", "12", "92,95,98,101,104,110,116", "0.125", "16000", "1100"]}
DT_OTHER = {"abm_Erefine_a0.06_T300_dt0.5.json": ["0.06", "300", "20", "54,56,58,60,62,64", "0.5", "16000", "1100"],     # time-step check of the other conditions (Fig. 5, Table S5)
            "abm_Erefine_a0.03_T150_dt0.5.json": ["0.03", "150", "20", "50,52,54,56,58,60", "0.5", "16000", "1100"],
            "abm_Erefine_a0.015_T300_dt0.5.json": ["0.015", "300", "16", "128,132,136,140,144,148", "0.5", "16000", "1100"],
            "abm_Erefine_a0.03_T500_dt0.5.json": ["0.03", "500", "16", "100,103,106,109,112,115,118", "0.5", "16000", "1100"],
            "abm_Erefine_a0.06_T300_dt0.25.json": ["0.06", "300", "20", "56,58,60,62,64,66", "0.25", "16000", "1100"],
            "abm_Erefine_a0.03_T150_dt0.25.json": ["0.03", "150", "20", "54,56,58,60,62,64", "0.25", "16000", "1100"]}
def abm_jobs():
    J = [("abm_killrate_v10.json", "abm_killrate.py", ["40", "10"])]
    J += [(f"abm_Esweep_a{a}_T{T}.json", "abm_Esweep.py", [a, T, n, "10", Es]) for a, T, n, Es in SWEEPS]
    J += [(f"abm_Erefine_a{a}_T{T}_dt1.json", "abm_Erefine.py", [a, T, n, Es, "1.0", "24000"]) for a, T, n, Es in REFINE]
    J += [("calibration.json", "calibrate.py", [])]
    J += [(f, "abm_Erefine.py", a) for f, a in DT.items()] + [(f, "abm_Erefine.py", a) for f, a in DT_OTHER.items()]
    J += [("dt_analysis.json", "dt_analysis.py", []), ("exp4_blockade.json", "exp4_licensing.py", ["30", "1.0"])]
    J += [("abm_killrate_v10_dt0.5.json", "abm_killrate.py", ["40", "10", "0.5"]), ("exp2.json", "exp2_branching.py", []), ("exp2b_extinction.json", "exp2b_extinction.py", []),
          ("exp5b_search.json", "exp5b_search.py", []), ("exp9_density.json", "exp9_density.py", [])]
    return J
if cmd[0] == "test": sys.exit(subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=HERE))
if cmd[0] == "list":
    for out, script, args in abm_jobs(): print(f"{out:45s} {script} {' '.join(args)}")
if cmd[0] in ("abm", "all"):
    os.makedirs(CACHE, exist_ok=True)
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", os.path.join(HERE, "abm", "libabm.so"), os.path.join(HERE, "abm", "abm.c"), "-lm"])
    for f in glob.glob(os.path.join(CACHE, "*")):                      # earlier results are inputs of the downstream agent-model scripts
        d = os.path.join(RES, os.path.basename(f)); (os.path.exists(d) and not FORCE) or shutil.copy(f, d)
    for out, script, args in abm_jobs():
        p = os.path.join(RES, out)
        if os.path.exists(p) and not FORCE: print(f"  [cached] {out}")
        else: run(script, *args, cwd=EX)
        shutil.copy(p, os.path.join(CACHE, out))
    for f in ("killtable_default.npz", "kappatable_default.npz"):
        if os.path.exists(os.path.join(RES, f)): shutil.copy(os.path.join(RES, f), os.path.join(CACHE, f))
    print("agent-model results are in results/abm_cache")
if cmd[0] in ("data", "all"):
    if not os.path.exists(os.path.join(CACHE, "calibration.json")): sys.exit("run 'python reproduce.py abm' first")
    if FORCE:
        for f in ("cell.json", "threshold.json", "band_samples.json", "band_summary.json", "tipping.json", "abm.json"):
            p = os.path.join(RES, f); os.path.exists(p) and os.remove(p)
        for f in glob.glob(os.path.join(RES, "growth_*.npz")) + glob.glob(os.path.join(RES, "killlaws_*.npz")): os.remove(f)
    if not os.path.exists(os.path.join(RES, "cell.json")): run("s1_cell.py")
    for _ in range(10):                                                 # s2_threshold.py works in 230 s chunks and resumes; repeat until the band is complete
        if os.path.exists(os.path.join(RES, "band_summary.json")): break
        run("s2_threshold.py")
    else: sys.exit("s2_threshold.py did not finish the uncertainty band in 10 calls")
    if not os.path.exists(os.path.join(RES, "tipping.json")): run("s3_tipping.py")
    run("s4_abm.py")
if cmd[0] in ("figures", "all"):
    for s_ in ("make_numbers.py", "make_si_tables.py", "make_figures.py"): run(s_)
if cmd[0] not in ("test", "list", "abm", "data", "figures", "all"): print(__doc__)
