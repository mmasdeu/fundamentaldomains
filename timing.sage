# Running time of the Gamma-equivalence test (Algorithm 1) as a function of
# the distance to the standard vertex.
#
# F = Q(phi), phi^2 = phi + 1, p = (-5 phi + 2) of norm 31, N^- = N^+ = 1.
# For each distance D we draw SAMPLES pairs of random vertices at distance D
# and time the equivalence test. Output: timing.csv and time_distance_nf.png.
#
# Usage:  sage timing.sage [SAMPLES]

import sys
import time
import random
sys.path.insert(0, '.')
from btquotients_nf import BruhatTitsQuotientNF

SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 100
x = polygen(QQ, 'x')
F.<phi> = NumberField(x^2 - x - 1)
P = F.ideal(-5*phi + 2)
X = BruhatTitsQuotientNF(P, 1)
T = X.get_tree()
q = P.norm()
rng = random.Random(int(2025))


def random_vertex(D):
    # Normal form [[1, 0], [r, q^D]] with r uniform modulo q^D: a uniformly
    # random vertex among the q^D vertices at distance D whose normal form has
    # a = 0 (these are q/(q+1) of all the vertices at distance D).
    return T.vertex(Matrix(F, 2, 2, [1, 0, rng.randint(0, int(q**D) - 1), q**D]))


X._are_equivalent(random_vertex(1), random_vertex(1))   # warm up
rows = []
for D in range(0, 101, 10):
    ts = []
    for _ in range(SAMPLES):
        u, v = random_vertex(D), random_vertex(D)
        X._cached_equivalent.clear()
        t = time.perf_counter()
        X._are_equivalent(u, v)
        ts.append(1000 * (time.perf_counter() - t))
    ts.sort()
    rows.append((D, sum(ts) / len(ts), ts[0], ts[len(ts) // 4], ts[len(ts) // 2],
                 ts[(3 * len(ts)) // 4], ts[-1]))
    print("D=%3d  avg %.1f ms  min %.1f  median %.1f  max %.1f"
          % (D, rows[-1][1], rows[-1][2], rows[-1][4], rows[-1][6]), flush=True)

with open("timing.csv", "w") as fh:
    fh.write("distance,avg_ms,min_ms,q1_ms,median_ms,q3_ms,max_ms\n")
    for r in rows:
        fh.write(",".join("%.3f" % a if i else "%d" % a for i, a in enumerate(r)) + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
Ds = [r[0] for r in rows]
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.fill_between(Ds, [r[2] for r in rows], [r[6] for r in rows], color="0.85", label="minimum to maximum")
ax.fill_between(Ds, [r[3] for r in rows], [r[5] for r in rows], color="0.65", label="interquartile range")
ax.plot(Ds, [r[1] for r in rows], "k-o", ms=3, label="mean")
ax.set_xlabel("distance to the standard vertex")
ax.set_ylabel("time (ms)")
ax.set_ylim(bottom=0)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("time_distance_nf.png", dpi=200)
