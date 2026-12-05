"""E4: estimation and monitoring with the exact feature covariance (generalized least squares).
The residual statistic is referred to a chi-square distribution; no empirical calibration."""
import sys, os, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, scipy.stats as st
from vss.core import apply_schedule, compile_circuit, empirical_y, dem_mechanisms, model_y, feature_covariance
from vss.bank import load, nominal_noise, universe, nuisance_adjusted, identifiable

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
rng = np.random.default_rng(20261119)
code = "color"
P = pickle.load(open(f"/tmp/e1_{code}.pkl", "rb"))
E1 = json.load(open(f"{OUT}/e1_{code}.json"))
feats, nd, D, U = P["feats"], P["nd"], P["D"], [tuple(e) for e in P["U"]]
M0, coords, nq = load(code)
scheds = {s.name: s for s in P["scheds"]}
Ms = {n: apply_schedule(M0, s) for n, s in scheds.items()}
bank = E1["frontier"]["1.5"]["bank"]
SH = 60_000
t0 = time.time()
nB = D[bank[0]]["B"].shape[1]


def whiteners(theta):
    """Inverse Cholesky factors of the exact feature covariance of each unit at (nominal baseline, theta)."""
    Ls = {}
    for n in bank:
        nz = nominal_noise(nq); nz.theta = dict(theta)
        C = feature_covariance(dem_mechanisms(compile_circuit(Ms[n], nq, nz, coords))[0], feats, nd, SH)
        Ls[n] = np.linalg.cholesky(C)
    return Ls


def stack(Ls, cols):
    return np.vstack([np.linalg.solve(Ls[n], cols[n]) for n in bank])


Bc = {n: D[n]["B"] for n in bank}; Ac = {n: D[n]["A"] for n in bank}
L0 = whiteners({})
M0w = np.hstack([stack(L0, Bc), stack(L0, Ac)])
u0, s0, _ = np.linalg.svd(M0w, full_matrices=False); rank = int((s0 > 1e-10 * s0.max()).sum())
dof = M0w.shape[0] - rank
# identifiability does not depend on the weights
Bw = stack(L0, Bc); Aw = stack(L0, Ac)
ub, sb, _ = np.linalg.svd(Bw, full_matrices=False); ub = ub[:, sb > 1e-10 * sb.max()]
ok, _ = identifiable(Aw - ub @ (ub.T @ Aw))
print(f"E4 bank {len(bank)} units, {M0w.shape[0]} features, rank {rank}, dof {dof}, identifiable {ok.sum()}/{len(U)}", flush=True)


def fit(Y, Ls):
    Mw = np.hstack([stack(Ls, Bc), stack(Ls, Ac)])
    yw = np.concatenate([np.linalg.solve(Ls[n], Y[n] - D[n]["base"]) for n in bank])
    u, s, vt = np.linalg.svd(Mw, full_matrices=False); keep = s > 1e-10 * s.max()
    phi = vt[keep].T @ ((u[:, keep].T @ yw) / s[keep])
    res = yw - u[:, keep] @ (u[:, keep].T @ yw)
    return phi, float(res @ res)


def two_step(Y):
    phi, _ = fit(Y, L0)
    th = {e: max(0.0, float(phi[nB + j])) for j, e in enumerate(U) if ok[j]}
    th = {e: v for e, v in th.items() if v > 5e-4}
    return fit(Y, whiteners(th))


def dataset(theta, seed):
    Y = {}
    for i, n in enumerate(bank):
        nz = nominal_noise(nq); nz.theta = dict(theta)
        S = compile_circuit(Ms[n], nq, nz, coords).compile_detector_sampler(seed=seed * 1000 + i).sample(SH)
        Y[n] = empirical_y(S, feats)[0]
    return Y


active = [U[i] for i in rng.choice(np.where(ok)[0], 6, replace=False)]
th_true = {e: 4e-3 for e in active}
# omissions outside U: relative residual displacement in the whitened geometry
omit = sorted(set(universe(Ms.values(), coords, 3.2)) - set(U))
uM = u0[:, :rank]
nb = []
for e in omit:
    cols = {}
    for n in bank:
        nx = nominal_noise(nq); nx.p1 = nx.p2 = nx.pm = nx.pr = 0; nx.p_idle = np.zeros(nq); nx.theta = {e: 1e-3}
        mech, _ = dem_mechanisms(compile_circuit(Ms[n], nq, nx, coords, crosstalk_only=True))
        cols[n] = model_y(mech, feats, nd) / 1e-3
    b = np.concatenate([np.linalg.solve(L0[n], cols[n]) for n in bank])
    bp = b - uM @ (uM.T @ b)
    nb.append((float(np.linalg.norm(bp)), float(np.linalg.norm(b)), e))
nb.sort(key=lambda t: t[0] / t[1])
ratios = np.array([a / b for a, b, _ in nb])
blind = nb[0][2]; vis = max(nb, key=lambda t: t[0])[2]
print(f"E4 omissions {len(nb)}: blind (ratio<1e-6) {int((ratios < 1e-6).sum())}, min nonzero ratio {ratios[ratios > 1e-6].min():.3f}", flush=True)

NULL, ALT = 40, 12
null, est = [], []
for r in range(NULL):
    phi, q = two_step(dataset(th_true, seed=r)); null.append(q); est.append(phi[nB:].tolist())
    if r % 5 == 0: print(f"E4 null {r}: Q={q:.0f} dof={dof} ({time.time()-t0:.0f}s)", flush=True)
alt = {}
for lab, e, th_o in [("visible", vis, 6e-3), ("aliased", blind, 6e-3)]:
    th = dict(th_true); th[e] = th_o
    alt[lab] = [two_step(dataset(th, seed=500 + r + (0 if lab == "visible" else 100)))[1] for r in range(ALT)]
    print(f"E4 {lab} {e}: Q mean {np.mean(alt[lab]):.0f}", flush=True)
# detection strength scan for the most visible omission at the analytic threshold
thr = float(st.chi2.ppf(0.99, dof))
scan = {}
for th_o in [2.5e-4, 5e-4, 1e-3, 2e-3]:
    th = dict(th_true); th[vis] = th_o
    qs = [two_step(dataset(th, seed=900 + int(th_o * 1e6) + r))[1] for r in range(ALT)]
    scan[th_o] = qs
    print(f"E4 scan theta={th_o}: detected {sum(q > thr for q in qs)}/{ALT}", flush=True)
null = np.array(null)
json.dump(dict(bank=bank, shots_per_unit=SH, identifiable=ok.tolist(), U=[list(e) for e in U],
               active=[list(e) for e in active], theta_active=4e-3, estimates=est, dof=int(dof),
               threshold_chi2_99=thr, null_Q=null.tolist(),
               null_false_alarms=int((null > thr).sum()), ks_pvalue=float(st.kstest(null, st.chi2(dof).cdf).pvalue),
               alt_Q=alt, scan={str(k): v for k, v in scan.items()},
               omission_norms=[(a, b, list(e)) for a, b, e in nb], visible=list(vis), aliased=list(blind)),
          open(f"{OUT}/e4_{code}.json", "w"))
print("done", time.time() - t0)
