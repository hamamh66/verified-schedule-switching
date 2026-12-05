"""E6b: transitions that involve a synthesized unit. Optional third argument: radii to skip
(for the surface code E+(1) is empty, so r = 1 tests no crosstalk event). For every radius and every ordered pair of
verified units of the augmented bank (E8) with at least one synthesized unit, both three-round
trajectories that switch after the first or the second round are tested for fault distance."""
import sys, os, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from vss.core import apply_schedule
from vss.bank import load, candidate_schedules, universe, verify
from vss.synthesis import synthesize, counterexample_guided, retime_rounds
code, OUT = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "results")
E8 = json.load(open(f"{OUT}/e8_{code}.json"))
M0, coords, nq = load(code)
rules = {s.name: s for s in candidate_schedules(M0, coords)}
d_ref = E8["d_ref"]
RAD = [float(r) for r in E8["radii"]]
cf = {r: synthesize(M0, coords, radius=r)[0] for r in RAD}
base_units = [apply_schedule(M0, s) for s in rules.values()] + list(cf.values())
Eplus = {r: universe(base_units, coords, r) for r in RAD}
ret = {n: (lambda m, s=s: apply_schedule([m], s)) for n, s in rules.items()}
for n in E8["units"]:
    if n in ret: continue
    r = float(n.split("-")[1][1:])
    if n.startswith("cf-"):
        ret[n] = lambda m, r=r: synthesize([m], coords, radius=r)[0]
    else:
        tag = n.split("-")[2]
        rng = None if tag == "d" else np.random.default_rng(int(tag))
        _, S, _, _ = counterexample_guided(M0, nq, coords, Eplus[r], d_ref, verify, rng)
        ret[n] = (lambda m, S=frozenset(S): synthesize([m], coords, pairs=S)[0]) if S else (lambda m: [m])
SKIP = set(float(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else set()   # radii with empty E+
t0 = time.time(); res = {}
for r in RAD:
    if r in SKIP: continue
    bank = E8["frontier_all"][str(r)]["bank"]
    tested = passed = 0; fails = []
    for a in bank:
        for b in bank:
            if E8["kind"][a] == "rule" and E8["kind"][b] == "rule": continue
            ok = True
            for seq in ([ret[a], ret[b], ret[b]], [ret[a], ret[a], ret[b]]):
                d = verify(retime_rounds(M0, seq), nq, coords, Eplus[r])[0]
                ok &= d >= d_ref
            tested += 1; passed += ok
            if not ok: fails.append([a, b])
    res[str(r)] = dict(bank=len(bank), tested=tested, passed=passed, failed=fails)
    print(code, r, res[str(r)]["bank"], tested, passed, f"({time.time()-t0:.0f}s)", flush=True)
    json.dump(res, open(f"{OUT}/e6b_{code}.json", "w"), indent=1)
