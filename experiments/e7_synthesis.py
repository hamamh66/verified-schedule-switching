"""E7: conflict-directed synthesis. For each radius r, the schedule in which no pair of E+(r)
has an opportunity: sublayers per layer, duration, residual opportunities, fault distance."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vss.core import apply_schedule, duration, spectator_pairs, compile_circuit
from vss.bank import load, candidate_schedules, universe, verify, nominal_noise
from vss.synthesis import synthesize
OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
res = {}
for code in ["color", "surface"]:
    t0 = time.time()
    M0, coords, nq = load(code)
    cands = [apply_schedule(M0, s) for s in candidate_schedules(M0, coords)]
    d_ref = verify(M0, nq, coords, [])[0]
    res[code] = dict(d_ref=d_ref, T_ref=duration(M0), rows={})
    for r in [1.0, 1.5, 2.0, 2.5, 3.0]:
        Ms, used = synthesize(M0, coords, radius=r)
        Eplus = universe(cands + [Ms], coords, r)
        left = sum(len(spectator_pairs(m, coords, r)) for m in Ms if m.pairs)
        d = verify(Ms, nq, coords, Eplus)[0]
        res[code]["rows"][str(r)] = dict(sublayers=sorted(used.values()), duration=duration(Ms), n_Eplus=len(Eplus),
                                         opportunities_left=left, fault_distance=d, verified=bool(d >= d_ref))
        print(code, r, res[code]["rows"][str(r)], f"({time.time()-t0:.0f}s)", flush=True)
json.dump(res, open(f"{OUT}/e7_synthesis.json", "w"), indent=1)
