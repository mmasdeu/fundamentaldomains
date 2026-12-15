# Recompute the quotient graphs of the triples of genus <= 3 and store them.
#
# Usage:  sage export_graphs.sage [IN] [OUT] [NCPUS] [STACK_GB]
#
# IN  (default data/genus_le_3.jsonl): one row per triple, as written by
#     summarize.sage.
# OUT (default data/graphs_genus_le_3.jsonl): the same rows, with the keys
#     "vertices": [{"id": i, "stab": |Gamma_v|, "val": v_p(det)}, ...] and
#     "edges": [{"id": j, "s": i1, "t": i2, "stab": |Gamma_e|}, ...]
#     describing the quotient graph Gamma \ T_p (stabilizer orders include
#     -1), and "boundary": the number of vertex identifications (= genus).
# Rows already present in OUT are skipped, so the run can be resumed.

import sys
import os
import json
import time
sys.path.insert(0, '.')
from btquotients_nf import BruhatTitsQuotientNF

IN = sys.argv[1] if len(sys.argv) > 1 else "data/genus_le_3.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/graphs_genus_le_3.jsonl"
NCPUS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
STACK = int(sys.argv[4]) if len(sys.argv) > 4 else 4
x = polygen(QQ, 'x')


def key(r):
    return json.dumps([r["label"], r["P"]["gens"], r["Nminus"]["gens"],
                       r["Nplus"]["gens"]])


def make_field(coeffs):
    return NumberField(sum(ZZ(c) * x**i for i, c in enumerate(coeffs)), 'phi')


def ideal_from_data(F, d):
    return F.ideal([F(sage_eval(s, locals={'phi': F.gen()})) for s in d["gens"]])


def graph_of(r, attempts=8):
    """
    Compute the quotient graph of the triple ``r``.

    The maximal order returned by PARI's ``alginit`` depends on PARI's random
    state, and when the type number of maximal O_F[1/p]-orders is > 1,
    non-conjugate orders give different groups Gamma and different quotient
    graphs (with the same genus and the same Euler characteristic). To store
    the graph of the tabulation run, we recompute with fresh orders until the
    numbers of vertices and edges agree with those in ``r``.
    """
    pari.allocatemem(10**8, STACK * 2**30, silent=True)
    F = make_field(r["coeffs"])
    P, Nm, Np = [ideal_from_data(F, r[k]) for k in ("P", "Nminus", "Nplus")]
    t = time.time()
    seen = []
    for k in range(attempts):
        X = BruhatTitsQuotientNF(P, Nm, Np, seed=int(k))   # new instance: new alginit
        X.compute_quotient()
        V = X.get_vertex_list()
        E = X.get_edge_list()
        assert X.genus() == r["genus"]
        seen.append((len(V), len(E)))
        if (len(V), len(E)) == (r["num_vertices"], r["num_edges"]):
            break
    else:
        raise RuntimeError("graphs found %s, tabulated %s" % (seen, (r["num_vertices"], r["num_edges"])))
    vs = X.get_vertex_stabs()
    es = X.get_edge_stabilizers()
    r = dict(r)
    r["vertices"] = [{"id": int(v.label), "stab": len(s), "val": int(v.valuation)}
                     for v, s in zip(V, vs)]
    r["edges"] = [{"id": j, "s": int(e.origin.label), "t": int(e.target.label),
                   "stab": len(s)} for j, (e, s) in enumerate(zip(E, es))]
    chi = X.euler_characteristic()
    assert chi == X.expected_euler_characteristic()
    r["boundary"] = len(X.get_boundary_data()[1])
    r["other_graphs"] = sorted(set(seen) - {(len(V), len(E))})
    r["graph_time"] = float("%.2f" % (time.time() - t))
    return r


@parallel(ncpus=NCPUS)
def work(rj):
    r = json.loads(rj)
    try:
        return json.dumps(graph_of(r))
    except Exception as e:
        return json.dumps({"key": key(r), "error": repr(e)[:300]})


rows = [json.loads(l) for l in open(IN)]
done = set()
if os.path.exists(OUT):
    done = {key(json.loads(l)) for l in open(OUT)}
todo = [r for r in rows if key(r) not in done]
todo.sort(key=lambda r: r.get("time", 0))
print("%s rows, %s to do" % (len(rows), len(todo)), flush=True)
t0 = time.time()
with open(OUT, "a") as fh:
    for i, (_, res) in enumerate(work([json.dumps(r) for r in todo])):
        d = json.loads(res) if isinstance(res, str) else {"error": repr(res)}
        if "error" in d:
            print("ERROR", d, flush=True)
            continue
        fh.write(res + "\n")
        fh.flush()
        if i % 25 == 0:
            print("%6.0fs %s/%s" % (time.time() - t0, i + 1, len(todo)), flush=True)
print("finished in %.0fs" % (time.time() - t0), flush=True)
