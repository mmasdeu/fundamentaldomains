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
#     "types" lists the graphs of all the conjugacy classes of Eichler
#     O_F[1/p]-orders (more than one when "type_number" > 1); "vertices" and
#     "edges" are those of the first one, the order computed by PARI.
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


def one_graph(X):
    X.compute_quotient()
    V = X.get_vertex_list()
    E = X.get_edge_list()
    vs = X.get_vertex_stabs()
    es = X.get_edge_stabilizers()
    chi = X.euler_characteristic()
    assert chi == X.expected_euler_characteristic()
    return {"vertices": [{"id": int(v.label), "stab": len(s), "val": int(v.valuation)}
                         for v, s in zip(V, vs)],
            "edges": [{"id": j, "s": int(e.origin.label), "t": int(e.target.label),
                       "stab": len(s)} for j, (e, s) in enumerate(zip(E, es))],
            "genus": int(X.genus()),
            "boundary": len(X.get_boundary_data()[1])}


def graph_of(r):
    """
    Compute the quotient graphs of the triple ``r``, one for each conjugacy
    class of Eichler O_F[1/p]-orders of level N^+ (see the method
    ``type_representatives`` of ``BruhatTitsQuotientNF``). When there is more
    than one class, the groups Gamma are not conjugate and the quotient graphs
    may differ; their genus and Euler characteristic agree.
    """
    pari.allocatemem(10**8, STACK * 2**30, silent=True)
    F = make_field(r["coeffs"])
    P, Nm, Np = [ideal_from_data(F, r[k]) for k in ("P", "Nminus", "Nplus")]
    t = time.time()
    X0 = BruhatTitsQuotientNF(P, Nm, Np)
    types = []
    for Q in X0.type_representatives():
        X = X0 if Q is None else BruhatTitsQuotientNF(P, Nm, Np, neighbour=Q)
        g = one_graph(X)
        assert g["genus"] == r["genus"]
        g["neighbour"] = None if Q is None else {"norm": int(Q.norm()),
                                                 "gens": [str(a) for a in Q.gens()]}
        types.append(g)
    found = [(len(g["vertices"]), len(g["edges"])) for g in types]
    assert (r["num_vertices"], r["num_edges"]) in found, (found, r["num_vertices"], r["num_edges"])
    r = dict(r)
    r.pop("other_graphs", None)
    r["type_number"] = len(types)
    r["types"] = types
    # the graph of the order computed by PARI (with a fixed seed)
    r["vertices"], r["edges"], r["boundary"] = (types[0]["vertices"], types[0]["edges"],
                                                types[0]["boundary"])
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
