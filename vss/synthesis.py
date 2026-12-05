"""Conflict-directed schedule synthesis.

A two-qubit layer is split into sublayers so that no pair of a given coupling set is a
spectator pair in any sublayer. Gates are the vertices of a conflict graph; two gates are
joined when a coupling of the set has one qubit in each. A proper colouring gives the
sublayers. Gate order between layers is unchanged."""
from __future__ import annotations
import itertools
from .core import Moment, TWO_Q, _pairs_to_ops, dist


def conflict_graph(moment, coords, pairs=None, radius=None):
    """Edges between gates of one moment that expose a coupling: either a pair of `pairs`
    or, if `pairs` is None, any two qubits of distinct gates within `radius`."""
    gates = [(a, b) for _, a, b in moment.pairs]
    pset = None if pairs is None else {tuple(sorted(p)) for p in pairs}
    adj = {g: set() for g in gates}
    for g, h in itertools.combinations(gates, 2):
        hit = False
        for q in g:
            for r in h:
                if pset is not None:
                    hit |= (min(q, r), max(q, r)) in pset
                else:
                    hit |= dist(coords, q, r) <= radius + 1e-9
        if hit:
            adj[g].add(h); adj[h].add(g)
    return adj


def colour(adj):
    """Greedy colouring in order of decreasing saturation (DSATUR). Isolated gates get colour 0."""
    col = {}
    todo = {g for g in adj if adj[g]}
    for g in adj:
        if not adj[g]:
            col[g] = 0
    while todo:
        g = max(todo, key=lambda x: (len({col[n] for n in adj[x] if n in col}), len(adj[x]), x))
        used = {col[n] for n in adj[g] if n in col}
        c = 0
        while c in used:
            c += 1
        col[g] = c; todo.remove(g)
    return col


def synthesize(moments, coords, pairs=None, radius=None):
    """Return retimed moments in which the couplings of `pairs` (or all pairs within `radius`)
    have no opportunity, and the number of sublayers used per two-qubit layer type."""
    out, used = [], {}
    cache = {}
    for m in moments:
        if not m.pairs:
            out.append(m); continue
        if m.key not in cache:
            cache[m.key] = colour(conflict_graph(m, coords, pairs, radius))
        col = cache[m.key]
        k = max(col.values()) + 1
        used[m.key] = k
        if k == 1:
            out.append(m); continue
        ann = [o for o in m.ops if o[0] == "@"]
        other = [o for o in m.ops if o[0] != "@" and o[0] not in TWO_Q]
        for c in range(k):
            sub = [p for p in m.pairs if col[(p[1], p[2])] == c]
            ops = (other if c == 0 else []) + _pairs_to_ops(sub) + (ann if c == k - 1 else [])
            out.append(Moment(ops=ops, pairs=sub, key=m.key + (f"s{c}",)))
    return out, used


def witness_pairs(errs):
    """Crosstalk pairs appearing in an undetectable logical error returned by the verifier."""
    out = []
    for e in errs:
        for loc in e.circuit_error_locations[:1]:
            if loc.instruction_targets.gate in ("E", "CORRELATED_ERROR"):
                q = sorted(t.gate_target.value for t in loc.flipped_pauli_product)
                if len(q) == 2:
                    out.append((q[0], q[1]))
    return out


def counterexample_guided(moments, nq, coords, Eplus, d_ref, verify, rng=None, max_iter=400):
    """Serialize only what the verifier's witnesses require. Start from the reference timing;
    while an undetectable logical error with fewer than d_ref events exists, remove the
    opportunity of one crosstalk pair of that witness and re-verify. Terminates because each
    step removes a pair of E+ and the conflict-free schedule has no crosstalk event.
    Returns (moments, serialized pairs, fault distance, iterations)."""
    S = set()
    for it in range(max_iter):
        Ms, _ = synthesize(moments, coords, pairs=S) if S else (moments, {})
        d, errs = verify(Ms, nq, coords, Eplus)
        if d >= d_ref:
            return Ms, S, d, it
        wp = [p for p in witness_pairs(errs) if p not in S]
        if not wp:
            raise RuntimeError("witness without a removable crosstalk pair")
        S.add(wp[0] if rng is None else wp[int(rng.integers(len(wp)))])
    raise RuntimeError("no verified schedule within max_iter")


def retime_rounds(moments, retimers):
    """Per-round retiming: the k-th occurrence of each two-qubit layer type belongs to round k
    and is retimed by retimers[min(k, len(retimers) - 1)], a function moment -> list of moments."""
    count, out = {}, []
    for m in moments:
        if not m.pairs:
            out.append(m); continue
        k = count.get(m.key, 0); count[m.key] = k + 1
        out.extend(retimers[min(k, len(retimers) - 1)](m))
    return out
