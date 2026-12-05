"""E9: targeted hardening under a localized coupling defect, distance-5 surface code.
At window ONSET the four nearest spectator pairs of one qubit switch on. Policies:
  fixed-ref          reference unit throughout
  hedge-rule         rule-based unit verified for E+(1.5) (serializes every layer along x-stripes)
  hedge-cf           conflict-free unit for E+(1.5) (no opportunity for any nearest pair)
  adaptive-hedge     reference + probes; on alarm, move to hedge-rule and stop probing
  adaptive-targeted  reference + probes; on alarm, synthesize the unit in which the flagged
                     pairs have no opportunity, verify it, keep probing
  oracle-targeted    privileged: reference before onset, unit synthesized for the true pairs after
Estimation is generalized least squares with the exact feature covariance; a coupling is flagged
when its standardized estimate exceeds the Bonferroni threshold at level ALPHA per window.
Decisions in a window use the detector records of its SHOTS_W trajectories. The failure rate of
that window is estimated from an independent sample of NEVAL trajectories with the same allocation
and coupling state, and is reported per unit elapsed time (gate moments)."""
import sys, os, json, time, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pymatching, scipy.stats as st
from vss.core import (apply_schedule, compile_circuit, duration, empirical_y, dem_mechanisms, feature_set_from,
                      feature_covariance)
from vss.bank import load, nominal_noise, candidate_schedules, universe, design, identifiable, verify
from vss.synthesis import synthesize

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
SEEDS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "7,11,13,17,19,23,29,31,37,41").split(",")]
MODE = sys.argv[3] if len(sys.argv) > 3 else "run"
W, ONSET, SHOTS_W, ETA, THETA, ALPHA = 12, 4, 40_000, 0.2, 2e-3, 0.01
NEVAL, NB = 20_000_000, 20_000_000
SITES = {"data-27": 27, "aux-site": None}
M0, coords, nq = load("surface")
sc = {s.name: s for s in candidate_schedules(M0, coords)}
PROBES = ["xstripe-L0", "xstripe-L1", "xstripe-L2", "xstripe-L3"]
allM = [apply_schedule(M0, s) for s in sc.values()]
near = universe(allM, coords, 1.5)
U = universe(allM, coords, 2.0)
deg = {}
for e in near:
    for q in e: deg[q] = deg.get(q, 0) + 1
data_q = set([tt for m in M0 for n, tt in m.ops if n in ("M", "MX")][-1])   # final transversal readout
SITES["aux-site"] = min(q for q in deg if deg[q] == 4 and q not in data_q)
UNITS = {"ref": M0, "hedge-rule": apply_schedule(M0, sc["xstripe-all"]), "hedge-cf": synthesize(M0, coords, radius=1.5)[0]}
for p in PROBES: UNITS[p] = apply_schedule(M0, sc[p])
t0 = time.time()
DEC, T, DSG, LCH = {}, {}, {}, {}
nd = compile_circuit(M0, nq, nominal_noise(nq), coords).num_detectors
mx = []
for n in ["ref"] + PROBES:
    nz = nominal_noise(nq); nz.theta = {e: 2e-3 for e in U}
    mx.append(dem_mechanisms(compile_circuit(UNITS[n], nq, nz, coords))[0])
feats = feature_set_from(mx, nd)


def register(name, Ms, with_design):
    UNITS[name] = Ms; T[name] = duration(Ms)
    c0 = compile_circuit(Ms, nq, nominal_noise(nq), coords)
    DEC[name] = pymatching.Matching.from_detector_error_model(c0.detector_error_model(decompose_errors=True))
    if with_design:
        DSG[name] = design(Ms, nq, coords, U, feats, nd)
        C = feature_covariance(dem_mechanisms(c0)[0], feats, nd, 1.0)
        C += 1e-12 * np.trace(C) / len(C) * np.eye(len(C))
        LCH[name] = np.linalg.cholesky(C)


for n in list(UNITS): register(n, UNITS[n], n in ["ref"] + PROBES)
print(f"{len(feats)} features, units ready ({time.time()-t0:.0f}s)", flush=True)
_cc = {}
def run(name, theta, shots, seed):
    k = (name, tuple(sorted(theta.items())))
    if k not in _cc:
        nz = nominal_noise(nq); nz.theta = dict(theta); _cc[k] = compile_circuit(UNITS[name], nq, nz, coords)
    d, o = _cc[k].compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return d, int((DEC[name].decode_batch(d) != o).any(1).sum())


def estimate(Y, N):
    names = list(Y)
    Bw = np.vstack([np.linalg.solve(LCH[n], DSG[n][1]) * np.sqrt(N[n]) for n in names])
    Aw = np.vstack([np.linalg.solve(LCH[n], DSG[n][2]) * np.sqrt(N[n]) for n in names])
    yw = np.concatenate([np.linalg.solve(LCH[n], Y[n] - DSG[n][0]) * np.sqrt(N[n]) for n in names])
    u, s, _ = np.linalg.svd(Bw, full_matrices=False); u = u[:, s > 1e-10 * s.max()]
    Ap = Aw - u @ (u.T @ Aw); yp = yw - u @ (u.T @ yw)
    ok, _ = identifiable(Ap)
    ua, sa, vta = np.linalg.svd(Ap, full_matrices=False); keep = sa > 1e-6 * sa.max()
    pinv = (vta[keep].T / sa[keep]) @ ua[:, keep].T
    th = pinv @ yp; sd = np.sqrt(np.einsum("ij,ij->i", pinv, pinv))
    return th, sd, ok


def allocation(work, probing=True):
    k = int(ETA * SHOTS_W) // len(PROBES) if probing else 0
    return {work: SHOTS_W - k * len(PROBES), **({p: k for p in PROBES} if probing else {})}


_rc = {}
def rate(alloc, theta, shots=None):
    """Failures per unit elapsed time of an allocation at a coupling state (independent sample)."""
    shots = shots or NEVAL
    key = (tuple(sorted(alloc.items())), tuple(sorted(theta.items())), shots)
    if key not in _rc:
        tot = sum(alloc.values()); f = el = 0
        for i, (n, s) in enumerate(sorted(alloc.items())):
            m = int(round(shots * s / tot)); c = 0
            while c < m:
                b = min(500_000, m - c); f += run(n, theta, b, 7 * 10**8 + (zlib.crc32(repr(key).encode()) + 977 * i + c) % 10**8)[1]; c += b
            el += m * T[n]
        _rc[key] = (f, el)
    return _rc[key]


def window(work, theta, seed, probing=True):
    alloc = allocation(work, probing)
    Y, N = {}, {}
    if probing:
        for i, (n, s) in enumerate(alloc.items()):
            if n in DSG:
                d, _ = run(n, theta, s, seed + i); Y[n] = empirical_y(d, feats)[0]; N[n] = s
    f, el = rate(alloc, theta)
    return Y, N, f, el


def flagged(Y, N):
    th, sd, ok = estimate(Y, N)
    z = np.where(ok, th / np.maximum(sd, 1e-30), 0.0)
    zc = float(st.norm.isf(ALPHA / max(1, int(ok.sum()))))
    return {U[j] for j in np.where(z > zc)[0]}, float(z.max()), zc, int(ok.sum())


if MODE == "null":       # empirical false-alarm rate of the analytic threshold
    n_fa, R = 0, 200
    for r in range(R):
        Y, N, _, _ = window("ref", {}, 5 * 10**8 + r * 10)
        F, zmax, zc, nid = flagged(Y, N); n_fa += bool(F)
        if r % 25 == 0: print(f"null {r}: zmax {zmax:.2f} zc {zc:.2f} ident {nid} false alarms {n_fa} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(dict(windows=R, false_alarms=n_fa, alpha=ALPHA, zcrit=zc, identifiable=nid), open(f"{OUT}/e9_null.json", "w"))
    sys.exit()

log, hard = [], []
for site, q in SITES.items():
    act = [e for e in near if q in e]
    register(f"oracle-{site}", synthesize(M0, coords, pairs=act)[0], False)
    for seed in SEEDS:
        st_h = {"unit": "ref", "probing": True, "alarm": None}
        st_t = {"unit": "ref", "S": set(), "alarm": None, "n": 0}
        for w in range(W):
            theta = {e: THETA for e in act} if w >= ONSET else {}
            base = seed * 10**6 + w * 1000 + (0 if site == "data-27" else 5 * 10**5)
            rec = {}
            for i, pol in enumerate(["ref", "hedge-rule", "hedge-cf"]):
                rec["fixed-ref" if pol == "ref" else pol] = rate({pol: SHOTS_W}, theta)
            on = "ref" if w < ONSET else f"oracle-{site}"
            rec["oracle-targeted"] = rate({on: SHOTS_W}, theta)
            # adaptive-hedge
            Y, N, f, el = window(st_h["unit"], theta, base + 100, st_h["probing"]); rec["adaptive-hedge"] = (f, el)
            if st_h["probing"]:
                F, _, _, _ = flagged(Y, N)
                if F: st_h.update(unit="hedge-rule", probing=False, alarm=w)
            # adaptive-targeted
            Y, N, f, el = window(st_t["unit"], theta, base + 200, True); rec["adaptive-targeted"] = (f, el)
            F, zmax, zc, nid = flagged(Y, N)
            if F - st_t["S"]:
                st_t["S"] |= F; st_t["n"] += 1
                name = f"targeted-{site}-{seed}-{st_t['n']}"
                Ms = synthesize(M0, coords, pairs=st_t["S"])[0]
                d_v = verify(Ms, nq, coords, sorted(st_t["S"]))[0]
                register(name, Ms, True); st_t["unit"] = name
                if st_t["alarm"] is None: st_t["alarm"] = w
                hard.append(dict(site=site, seed=seed, window=w, flagged=sorted(map(list, st_t["S"])), n_true=len(st_t["S"] & set(act)),
                                 n_false=len(st_t["S"] - set(act)), n_active=len(act), duration=T[name], fault_distance=d_v))
            for pol, (f, e) in rec.items():
                log.append(dict(site=site, seed=seed, window=w, policy=pol, failures=f, elapsed=e))
        print(f"{site} seed {seed}: alarms hedge {st_h['alarm']} targeted {st_t['alarm']} S={len(st_t['S'])} unit T={T[st_t['unit']]} ({time.time()-t0:.0f}s)", flush=True)
# stationary rates for the break-even map (independent large samples)
rates = {}
for site, q in SITES.items():
    act = [e for e in near if q in e]
    for state, theta in [("clean", {}), ("exposed", {e: THETA for e in act})]:
        for lab, alloc in [("fixed-ref", {"ref": 1}), ("hedge-rule", {"hedge-rule": 1}), ("hedge-cf", {"hedge-cf": 1}),
                           ("ref+probes", allocation("ref")), ("targeted+probes", allocation(f"oracle-{site}")),
                           ("targeted", {f"oracle-{site}": 1})]:
            f, el = rate(alloc, theta, NB)
            rates[f"{site}|{state}|{lab}"] = dict(failures=f, elapsed=el, rate=f / el)
        print(f"rates {site} {state} ({time.time()-t0:.0f}s)", flush=True)
json.dump(dict(windows=W, onset=ONSET, shots_per_window=SHOTS_W, eta=ETA, theta=THETA, alpha=ALPHA, seeds=SEEDS,
               sites={k: int(v) for k, v in SITES.items()}, durations={k: T[k] for k in ["ref", "hedge-rule", "hedge-cf"] + PROBES},
               n_features=len(feats), n_eval=NEVAL, n_stationary=NB, log=log, hardening=hard, rates=rates), open(f"{OUT}/e9_surface.json", "w"))
print("done", time.time() - t0)
