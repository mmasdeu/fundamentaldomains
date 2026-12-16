# Check the statements of Section 5 of the article against the data in data/.
#
# Usage:  sage paper_checks.sage [DATADIR] [--no-sage]
#
# Every check prints the value stated in the article and the value computed
# from the data, and the script stops with an AssertionError at the first
# disagreement. The checks are:
#
#  1. the numbers of totally real fields within the discriminant bounds
#     (data/fields.json, written by fetch_fields.py);
#  2. the numbers of candidate triples, by degree, and the running times;
#  3. the Euler characteristic check, and the consistency of each quotient
#     graph: connected, bipartite with respect to the parity of v_p(det),
#     first Betti number equal to the genus, and Euler characteristic
#     sum 1/|Gamma_v| - sum 1/|Gamma_e| (in Gamma/{+-1}) equal to the
#     mass formula;
#  4. Table 2 (curves and triples by degree and genus);
#  5. the second test: for every curve X_{D,N}, the triples of the list with
#     D = p N^- are exactly the orbits of the primes p | D under the
#     automorphisms of F fixing D and N, and all of them have the same genus;
#  6. the type numbers, recomputed as the order of the quotient of Cl^+(F)
#     by the squares and the classes of p, of the primes dividing N^-, and of
#     the primes exactly dividing N^+ to an odd power;
#  7. the comparison of the quotient graphs of the two types when the type
#     number is 2;
#  8. (unless --no-sage) over Q, the comparison with the implementation of
#     sage.modular.btquotients for the triples with N^+ = (1) and p odd,
#     where it does not need Magma.
#
# It takes less than a minute.

import sys
import os
import json
import gzip
from collections import Counter, defaultdict
import networkx as nx
from networkx.algorithms.isomorphism import (categorical_node_match,
                                             categorical_multiedge_match)

args = [a for a in sys.argv[1:] if not a.startswith('--')]
DATA = args[0] if args else 'data'
RUN_SAGE = '--no-sage' not in sys.argv
x = polygen(QQ, 'x')


def load_jsonl(name):
    fn = os.path.join(DATA, name)
    op = gzip.open if fn.endswith('.gz') else open
    with op(fn, 'rt') as f:
        return [json.loads(l) for l in f]


def check(what, stated, computed):
    print("  %-58s stated %-22s data %s" % (what, stated, computed))
    assert stated == computed, what


fields_json = json.load(open(os.path.join(DATA, 'fields.json')))
cands = load_jsonl('all_candidates.jsonl.gz')
rows = load_jsonl('genus_le_3.jsonl')
graphs = load_jsonl('graphs_genus_le_3.jsonl')


def key(r):
    return (r['label'], tuple(r['P']['gens']), tuple(r['Nminus']['gens']),
            tuple(r['Nplus']['gens']))


_fields = {}


def field(r):
    if r['label'] not in _fields:
        F = NumberField(sum(ZZ(c) * x**i for i, c in enumerate(r['coeffs'])), 'phi')
        _fields[r['label']] = (F, F.automorphisms())
    return _fields[r['label']]


def ideal(F, d):
    return F.ideal([F(sage_eval(s, locals={'phi': F.gen()})) for s in d['gens']])


def image(s, I):
    return I.number_field().ideal([s(a) for a in I.gens()])


print("1. Fields within the discriminant bounds (Section 5.2)")
counts = {2: 257, 3: 305, 4: 1052, 5: 476, 6: 736, 7: 150, 8: 124, 9: 9}
for n, c in counts.items():
    check("totally real fields of degree %d" % n, c, len(fields_json[str(n)]))
labels = set(r['label'] for recs in fields_json.values() for r in recs)
check("every field with candidates is in fields.json", True,
      all(r['label'] in labels for r in cands))

print("2. Candidates and running times (Section 5.3)")
check("candidate triples", 17828, len(cands))
by_deg = Counter(r['degree'] for r in cands)
stated = {1: 1462, 2: 5667, 3: 4054, 4: 4861, 5: 818, 6: 945, 7: 0, 8: 21, 9: 0}
for n, c in stated.items():
    check("candidate triples over fields of degree %d" % n, c, by_deg[n])
status = Counter(r['status'] for r in cands)
check("computations finished", {'computed': 1015, 'genus_exceeds_bound': 16813},
      dict(status))
check("computed triples have genus <= 3", True,
      all(r['genus'] <= 3 for r in cands if r['status'] == 'computed'))
hours = sum(r['time'] for r in cands) / 3600
check("about 95 core-hours", 95, round(hours))
check("about eight minutes for Q", 8,
      round(sum(r['time'] for r in cands if r['degree'] == 1) / 60))
check("no single triple needed more than an hour", True,
      max(r['time'] for r in cands) < 3600)
check("most of the time is spent on degree 6", 6,
      max(by_deg, key=lambda n: sum(r['time'] for r in cands if r['degree'] == n)))

print("3. Euler characteristic and consistency of the graphs")
check("triples of genus <= 3", 1015, len(rows))
check("same triples in genus_le_3 and graphs_genus_le_3", True,
      set(map(key, rows)) == set(map(key, graphs)))
check("Euler characteristic check (3.1) for every triple", True,
      all(r['euler_check'] is True for r in rows))


def nxgraph(t, labels=True):
    G = nx.MultiGraph()
    for v in t['vertices']:
        G.add_node(v['id'], stab=v['stab'] if labels else 0)
    for e in t['edges']:
        G.add_edge(e['s'], e['t'], stab=e['stab'] if labels else 0)
    return G


bad = []
for r in graphs:
    for t in r.get('types', [r]):
        V, E = t['vertices'], t['edges']
        val = {v['id']: v['val'] for v in V}
        chi = (sum(1 / ZZ(v['stab']) for v in V)
               - sum(1 / ZZ(e['stab']) for e in E))
        ok = (nx.is_connected(nxgraph(t))
              and all((val[e['s']] - val[e['t']]) % 2 for e in E)
              and len(E) - len(V) + 1 == r['genus']
              and chi == QQ(r['euler_characteristic']))
        if not ok:
            bad.append(key(r))
check("graphs failing a consistency test", 0, len(bad))

print("4. Table 2")
table = {1: [(3, 6, 0), (11, 22, 0), (3, 6, 0), (18, 36, 0)],
         2: [(53, 22, 31), (87, 52, 54), (60, 34, 26), (110, 69, 61)],
         3: [(8, 7, 9), (36, 49, 23), (15, 11, 19), (41, 51, 31)],
         4: [(73, 26, 47), (85, 39, 46), (78, 43, 35), (88, 50, 38)],
         5: [(0, 0, 0), (0, 0, 0), (2, 2, 2), (3, 4, 2)],
         6: [(3, 2, 1), (16, 7, 9), (24, 11, 13), (19, 8, 11)]}
curves = defaultdict(set)
trip = Counter()
for r in rows:
    curves[(r['degree'], r['genus'])].add(tuple(r['curve_key']))
    trip[(r['degree'], r['genus'], r['e'] == 1 and r['f'] == 1)] += 1
for n in table:
    computed = [(len(curves[(n, g)]), trip[(n, g, True)], trip[(n, g, False)])
                for g in range(4)]
    check("row n = %d (curves, a, b) for g = 0..3" % n, table[n], computed)
check("no curves over fields of degree 7, 8 or 9", True,
      all(r['degree'] <= 6 for r in rows))
all_curves = set(tuple(r['curve_key']) for r in rows)
check("curves of genus <= 3", 836, len(all_curves))

print("5. Several primes for the same curve (Section 5.3)")
bycurve = defaultdict(list)
for r in rows:
    bycurve[tuple(r['curve_key'])].append(r)
mismatch = 0
for k, rs in bycurve.items():
    F, auts = field(rs[0])
    D = ideal(F, rs[0]['P']) * ideal(F, rs[0]['Nminus'])
    N = ideal(F, rs[0]['Nplus'])
    stab = [s for s in auts if image(s, D) == D and image(s, N) == N]
    orbits = set(min(str(image(s, p).pari_hnf()) for s in stab)
                 for p, _ in D.factor())
    if len(orbits) != len(rs) or len(set(r['genus'] for r in rs)) > 1:
        mismatch += 1
check("curves with a missing prime or two different genera", 0, mismatch)
check("curves with at least two primes", 165,
      sum(1 for rs in bycurve.values() if len(rs) >= 2))

print("6. Type numbers (Remark 2.2)")
_bnr = {}
types = Counter()
wrong = 0
for r in graphs:
    F, _ = field(r)
    if r['label'] not in _bnr:
        bnf = pari.bnfinit(F.pari_polynomial('phi'), 1)
        _bnr[r['label']] = pari.bnrinit(bnf, [1, [1] * F.degree()])
    bnr = _bnr[r['label']]
    cyc = [ZZ(c) for c in pari('(b)->b.cyc')(bnr)]
    P, Nm, Np = ideal(F, r['P']), ideal(F, r['Nminus']), ideal(F, r['Nplus'])
    gens = [P] + [q for q, _ in Nm.factor()] + [q for q, e in Np.factor() if e % 2]
    k = len(cyc)
    if k == 0:
        t = 1
    else:
        M = matrix(ZZ, [[ZZ(a) for a in pari.bnrisprincipal(bnr, pari(J), 0)] for J in gens]
                   + [[2 * (i == j) for j in range(k)] for i in range(k)])
        t = prod(a for a in M.elementary_divisors() if a != 0)
    types[t] += 1
    wrong += (t != r['type_number']) or (len(r.get('types', [r])) != t)
check("type numbers (order 1, order 2)", {1: 948, 2: 67}, dict(types))
check("triples whose stored type number or graphs disagree", 0, wrong)
t2 = [r for r in graphs if r['type_number'] == 2]
check("type number 2 by degree", {2: 30, 4: 35, 6: 2},
      dict(Counter(r['degree'] for r in t2)))

print("7. The two types when the type number is 2 (Section 5.3)")
nonisom = nonisom_plain = diffV = same_inv = 0
for r in t2:
    a, b = r['types']
    nonisom += not nx.is_isomorphic(
        nxgraph(a), nxgraph(b), node_match=categorical_node_match('stab', 0),
        edge_match=categorical_multiedge_match('stab', 0))
    nonisom_plain += not nx.is_isomorphic(nxgraph(a, False), nxgraph(b, False))
    diffV += len(a['vertices']) != len(b['vertices'])
    same_inv += (len(a['edges']) - len(a['vertices']) == len(b['edges']) - len(b['vertices']))
check("pairs never isomorphic, with stabilizers", 67, nonisom)
check("pairs not isomorphic as graphs", 64, nonisom_plain)
check("pairs with different numbers of vertices", 42, diffV)
check("pairs with the same first Betti number", 67, same_inv)

if RUN_SAGE:
    print("8. Comparison with sage.modular.btquotients over Q (Section 5.2)")
    from sage.modular.btquotients.btquotient import BruhatTitsQuotient
    Q1 = [r for r in graphs if r['degree'] == 1 and r['Nplus']['norm'] == 1]
    check("triples over Q with N^+ = (1)", 42, len(Q1))
    odd = [r for r in Q1 if r['P']['norm'] % 2]
    agree = 0
    for r in odd:
        Y = BruhatTitsQuotient(ZZ(r['P']['norm']), ZZ(r['Nminus']['norm']))
        agree += ((Y.genus(), Y.get_num_verts(), len(Y.get_edge_list()))
                  == (r['genus'], len(r['vertices']), len(r['edges'])))
    check("of them with p odd", 30, len(odd))
    check("same numbers of vertices and edges as Sage", 30, agree)

print("All the checks passed.")
