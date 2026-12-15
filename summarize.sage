# Summarize the output of tabulate.sage.
#
# Usage:  sage summarize.sage OUTDIR [G]
#
# Prints, for each degree and genus g <= G:
#   - the number of triples (p, N^-, N^+) up to Aut(F), split according to
#     whether p is unramified of degree one or not;
#   - the number of distinct curves X_{D,N^+} (D = p N^-) up to Aut(F);
# together with the status of the computations (timeouts, errors, Euler
# characteristic checks). Writes OUTDIR/genus_le_G.jsonl with all the triples
# of genus <= G.

import sys
import os
import json
import glob
from collections import Counter, defaultdict

outdir = sys.argv[1]
G = int(sys.argv[2]) if len(sys.argv) > 2 else 3
x = polygen(QQ, 'x')

rows = []
for fn in sorted(glob.glob(os.path.join(outdir, "results", "*.jsonl"))):
    rows.extend(json.loads(l) for l in open(fn))

status = Counter((r["degree"], r["status"]) for r in rows)
print("status by degree:")
for k in sorted(status):
    print("  ", k, status[k])
bad = [r for r in rows if r["status"] in ("timeout", "error")]
for r in bad[:20]:
    print("  BAD", r["label"], r["P"]["norm"], r["Nminus"]["norm"], r["Nplus"]["norm"], r["status"], r.get("error"))
euler_fail = [r for r in rows if r["status"] == "computed" and r.get("euler_check") is not True]
print("Euler characteristic checks failed or missing:", len(euler_fail))
for r in euler_fail[:20]:
    print("  ", r["label"], r["P"]["norm"], r["Nminus"]["norm"], r["Nplus"]["norm"], r.get("euler_check"))

small = [r for r in rows if r["status"] == "computed" and r["genus"] <= G]
fields = {}


def field(r):
    if r["label"] not in fields:
        F = NumberField(sum(ZZ(c) * x**i for i, c in enumerate(r["coeffs"])), 'phi')
        fields[r["label"]] = (F, F.automorphisms())
    return fields[r["label"]]


def ideal(F, d):
    return F.ideal([F(sage_eval(s, locals={'phi': F.gen()})) for s in d["gens"]])


triples = Counter()
curves = defaultdict(set)
for r in small:
    n, g = r["degree"], r["genus"]
    kind = "ef1" if r["e"] == 1 and r["f"] == 1 else "other"
    triples[(n, g, kind)] += 1
    F, auts = field(r)
    D = ideal(F, r["P"]) * ideal(F, r["Nminus"])
    Np = ideal(F, r["Nplus"])
    key = min((str(F.ideal([s(a) for a in D.gens()]).pari_hnf()),
               str(F.ideal([s(a) for a in Np.gens()]).pari_hnf())) for s in auts)
    curves[(n, g)].add((r["label"], key))
    r["curve_key"] = [r["label"], key[0], key[1]]

degrees = sorted(set(r["degree"] for r in rows))
print()
print("triples up to Aut(F) [p unramified of degree 1 + other p] and distinct curves")
print("deg | " + " | ".join("g=%d: triples (ef1+other), curves" % g for g in range(G + 1)))
tot = Counter()
for n in degrees:
    cells = []
    for g in range(G + 1):
        a, b, c = triples[(n, g, "ef1")], triples[(n, g, "other")], len(curves[(n, g)])
        tot[(g, 0)] += a; tot[(g, 1)] += b; tot[(g, 2)] += c
        cells.append("%3d (%3d+%3d), %3d" % (a + b, a, b, c))
    print("%3d | " % n + " | ".join(cells))
print("tot | " + " | ".join("%3d (%3d+%3d), %3d" % (tot[(g, 0)] + tot[(g, 1)], tot[(g, 0)], tot[(g, 1)], tot[(g, 2)]) for g in range(G + 1)))

with open(os.path.join(outdir, "genus_le_%d.jsonl" % G), "w") as fh:
    for r in small:
        fh.write(json.dumps(r) + "\n")
