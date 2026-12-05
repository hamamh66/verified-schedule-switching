"""E8: frontier with synthesized units. The bank of rule-based units (E1) is augmented with
conflict-free units and counterexample-guided units built for each radius, every unit is
verified at every radius, and identifiability is recomputed (Proposition 2).
Weights: exact feature covariance of each unit (inverse Cholesky factor), 1e5 trajectories."""
import sys, json, time, pickle, os, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from vss.core import (apply_schedule, compile_circuit, dem_mechanisms, feature_set_from, duration,
                      spectator_pairs, feature_covariance)
from vss.bank import load, nominal_noise, candidate_schedules, universe, verify, design, identifiable
from vss.synthesis import synthesize, counterexample_guided

RADII = [1.0, 1.5, 2.0, 2.5, 3.0]; R_U = 2.0; N_SHOTS = 100_000; SEEDS = [None, 1, 2]


def digest(Ms):
    return hashlib.sha1(repr([sorted((a, b) for _, a, b in m.pairs) for m in Ms]).encode()).hexdigest()[:10]


def run(code, out):
    t0 = time.time()
    M0, coords, nq = load(code)
    rules = candidate_schedules(M0, coords)
    units = {s.name: apply_schedule(M0, s) for s in rules}
    kind = {n: "rule" for n in units}
    d_ref = verify(M0, nq, coords, [])[0]
    seen = {digest(M): n for n, M in units.items()}
    cf = {r: synthesize(M0, coords, radius=r)[0] for r in RADII}
    base_units = list(units.values()) + list(cf.values())
    Eplus = {r: universe(base_units, coords, r) for r in RADII}
    info = {}
    for r in RADII:
        cands = [(f"cf-r{r}", cf[r], "conflict-free", None)]
        for sd in SEEDS:
            rng = None if sd is None else np.random.default_rng(sd)
            Ms, S, d, it = counterexample_guided(M0, nq, coords, Eplus[r], d_ref, verify, rng)
            cands.append((f"ceg-r{r}-{'d' if sd is None else sd}", Ms, "counterexample-guided", dict(serialized=len(S), iterations=it)))
        for name, Ms, k, extra in cands:
            h = digest(Ms)
            if h in seen:
                info.setdefault(seen[h], {}).setdefault("also", []).append(name); continue
            seen[h] = name; units[name] = Ms; kind[name] = k; info[name] = dict(extra or {})
        print(f"[{code}] synthesis r={r}: {len(units)} units ({time.time()-t0:.0f}s)", flush=True)
    names = list(units)
    U = universe(units.values(), coords, R_U)
    ver = {r: {n: verify(units[n], nq, coords, Eplus[r])[0] for n in names} for r in RADII}
    print(f"[{code}] verified ({time.time()-t0:.0f}s)", flush=True)
    mechs = []
    for n in names:
        nz = nominal_noise(nq); nz.theta = {e: 2e-3 for e in U}
        m, nd = dem_mechanisms(compile_circuit(units[n], nq, nz, coords)); mechs.append(m)
    feats = feature_set_from(mechs, nd)
    D = {}
    for i, n in enumerate(names):
        base, B, A = design(units[n], nq, coords, U, feats, nd)
        C = feature_covariance(dem_mechanisms(compile_circuit(units[n], nq, nominal_noise(nq), coords))[0], feats, nd, N_SHOTS)
        C += 1e-12 * np.trace(C) / len(C) * np.eye(len(C))
        L = np.linalg.cholesky(C)
        D[n] = dict(base=base, B=B, A=A, Bw=np.linalg.solve(L, B), Aw=np.linalg.solve(L, A), T=duration(units[n]),
                    opp={e: 0 for e in U})
        if i % 8 == 0: print(f"[{code}] design {i+1}/{len(names)} ({time.time()-t0:.0f}s)", flush=True)

    def frontier(bank):
        if not bank: return dict(bank=[], n_ident=0, smin=0.0)
        Bw = np.vstack([D[n]["Bw"] for n in bank]); Aw = np.vstack([D[n]["Aw"] for n in bank])
        u, s, _ = np.linalg.svd(Bw, full_matrices=False); u = u[:, s > 1e-10 * s.max()]
        Ap = Aw - u @ (u.T @ Aw)
        ok, _ = identifiable(Ap)
        smin = float(np.linalg.svd(Ap[:, ok], compute_uv=False).min()) if ok.any() else 0.0
        return dict(bank=bank, n_ident=int(ok.sum()), smin=smin, ident=[bool(x) for x in ok])

    res = dict(code=code, nq=nq, d_ref=d_ref, n_U=len(U), U=[list(e) for e in U], radii=RADII, units=names, kind=kind, info=info,
               durations={n: D[n]["T"] for n in names}, n_Eplus={str(r): len(Eplus[r]) for r in RADII},
               opportunities={n: {str(r): int(sum(len(spectator_pairs(m, coords, r)) for m in units[n] if m.pairs)) for r in RADII} for n in names},
               verified={str(r): ver[r] for r in RADII}, n_features=len(feats), frontier_rule={}, frontier_all={})
    for r in RADII:
        ok_units = [n for n in names if ver[r][n] >= d_ref]
        res["frontier_rule"][str(r)] = frontier([n for n in ok_units if kind[n] == "rule"])
        res["frontier_all"][str(r)] = frontier(ok_units)
        fr, fa = res["frontier_rule"][str(r)], res["frontier_all"][str(r)]
        print(f"[{code}] r={r}: rule bank {len(fr['bank'])} ident {fr['n_ident']} smin {fr['smin']:.3g} | "
              f"augmented bank {len(fa['bank'])} ident {fa['n_ident']} smin {fa['smin']:.3g}", flush=True)
    res["single_ref_identifiable"] = frontier(["ref"])["n_ident"]
    json.dump(res, open(f"{out}/e8_{code}.json", "w"), indent=1)
    pickle.dump(dict(feats=feats, nd=nd, D=D, U=U, kind=kind), open(f"/tmp/e8_{code}.pkl", "wb"))
    print(f"[{code}] done in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "results")
