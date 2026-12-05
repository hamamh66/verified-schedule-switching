"""E2: exact parity model against sampled features, 40 independent samples per unit (color code)."""
import sys, os, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from vss.core import apply_schedule, compile_circuit, empirical_y, dem_mechanisms, model_y, feature_covariance
from vss.bank import load, nominal_noise
OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
P = pickle.load(open("/tmp/e1_color.pkl", "rb"))
feats, nd, U = P["feats"], P["nd"], [tuple(e) for e in P["U"]]
M0, coords, nq = load("color"); scheds = {s.name: s for s in P["scheds"]}
SH, REP = 400_000, 40
res = {}; t0 = time.time()
for name in ["ref", "ystripe-all"]:
    nz = nominal_noise(nq); nz.theta = {e: 2e-3 for e in U}
    c = compile_circuit(apply_schedule(M0, scheds[name]), nq, nz, coords)
    mech = dem_mechanisms(c)[0]
    pred = model_y(mech, feats, nd)
    L = np.linalg.cholesky(feature_covariance(mech, feats, nd, SH))
    zmean, zsd, q, first = [], [], [], None
    for seed in range(1, REP + 1):
        y, var, m = empirical_y(c.compile_detector_sampler(seed=seed).sample(SH), feats)
        z = (y - pred) / np.sqrt(var); zmean.append(float(z.mean())); zsd.append(float(z.std()))
        w = np.linalg.solve(L, y - pred); q.append(float(w @ w))
        if first is None: first = dict(emp=y.tolist(), sd=np.sqrt(var).tolist())
    res[name] = dict(pred=pred.tolist(), **first, n_features=len(feats), shots=SH, replicates=REP,
                     z_mean=zmean, z_sd=zsd, chi2=q,
                     z_mean_avg=float(np.mean(zmean)), z_mean_se=float(np.std(zmean, ddof=1) / np.sqrt(REP)),
                     z_mean_sd=float(np.std(zmean, ddof=1)), chi2_mean=float(np.mean(q)), chi2_sd=float(np.std(q, ddof=1)))
    print(name, {k: round(v, 3) for k, v in res[name].items() if isinstance(v, float)}, f"({time.time()-t0:.0f}s)", flush=True)
json.dump(res, open(f"{OUT}/e2_color.json", "w"))
