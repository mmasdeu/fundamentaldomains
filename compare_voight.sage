# Compare the curves of genus <= 2 found by tabulate.sage with Voight's list
# of Shimura curves of genus at most two (shimbound-tables.txt, available at
# https://jvoight.github.io/shim-tables/ and in https://github.com/jvoight/shim-enum;
# the version of 2 August 2025 incorporates the errata to the article).
#
# Usage:  sage compare_voight.sage shimbound-tables.txt OUTDIR/genus_le_3.jsonl FIELDS.json
#
# Voight's list contains every curve X_0^D(N), without identifying curves that
# differ by an automorphism of F. We map each of them to the field of the same
# discriminant in FIELDS.json and identify them up to Aut(F). For [F:Q] even
# every such curve has a p-adic uniformization at every p | D; for [F:Q] odd we
# only keep the curves with D != (1).

import sys
import re
import json
from collections import defaultdict, Counter

vfile, mfile, ffile = sys.argv[1], sys.argv[2], sys.argv[3]
x = polygen(QQ, 'x')

text = open(vfile).read()
pat = re.compile(r'<(\d+), (\d+), (\d+), (\d+), <(\d+),[^>]*>, (\[[^\]]*\]), (\[(?:[^\[\]]|\[[^\]]*\])*\]), (\[(?:[^\[\]]|\[[^\]]*\])*\])>')
entries = [m.groups() for m in pat.finditer(text)]
print("Voight entries:", len(entries))

fields = json.load(open(ffile))
by_disc = defaultdict(list)
for n, recs in fields.items():
    for r in recs:
        by_disc[(int(n), r["disc_abs"])].append(r)

cache = {}


def my_field(label, coeffs):
    if label not in cache:
        F = NumberField(sum(ZZ(c) * x**i for i, c in enumerate(coeffs)), 'phi')
        cache[label] = (F, F.automorphisms())
    return cache[label]


def key(F, auts, D, N):
    return min((str(F.ideal([s(a) for a in D.gens()]).pari_hnf()),
                str(F.ideal([s(a) for a in N.gens()]).pari_hnf())) for s in auts)


voight = defaultdict(dict)
missing_fields = Counter()
for n, dF, ND, NN, g, poly, Dg, Ng in entries:
    n, dF, g = int(n), int(dF), int(g)
    if n % 2 == 1 and int(ND) == 1:
        continue
    Fv = NumberField(sum(QQ(c) * x**i for i, c in enumerate(sage_eval(poly))), 'a')
    target = None
    for r in by_disc.get((n, dF), []):
        F, auts = my_field(r["label"], r["coeffs"])
        if Fv.is_isomorphic(F):
            target = (r["label"], F, auts)
            break
    if target is None:
        missing_fields[(n, dF)] += 1
        continue
    label, F, auts = target
    emb = Fv.embeddings(F)[0]
    D = F.ideal([emb(Fv(c)) for c in sage_eval(Dg)])
    N = F.ideal([emb(Fv(c)) for c in sage_eval(Ng)])
    voight[(n, g)][(label,) + key(F, auts, D, N)] = (dF, int(ND), int(NN))

print("Voight curves whose field is not in the field list:", dict(missing_fields))

mine = defaultdict(dict)
for l in open(mfile):
    r = json.loads(l)
    if r["genus"] <= 2:
        mine[(r["degree"], r["genus"])][tuple(r["curve_key"])] = (r["disc"], r["P"]["norm"] * r["Nminus"]["norm"], r["Nplus"]["norm"])

degrees = sorted(set(n for n, g in list(voight) + list(mine)))
ok = True
for n in degrees:
    for g in range(3):
        V, M = voight[(n, g)], mine[(n, g)]
        only_v = set(V) - set(M)
        only_m = set(M) - set(V)
        print("degree %s genus %s: Voight %s, ours %s, only Voight %s, only ours %s"
              % (n, g, len(V), len(M), len(only_v), len(only_m)))
        for k in list(only_v)[:10]:
            print("    only Voight:", V[k], k[0])
        for k in list(only_m)[:10]:
            print("    only ours:  ", M[k], k[0])
        ok = ok and not only_v and not only_m
print("identical" if ok else "DIFFERENCES FOUND")
