# Consistency checks for btquotients_nf.py.
#
# Run from this directory with:   sage validate.sage
#
# 1. Over Q: compare with Sage's BruhatTitsQuotient (when it runs without
#    Magma) and with the genus of the Shimura curve X_0^D(N) (Ogg's formula).
# 2. Over totally real fields: compare the Euler-Poincare characteristic
#        chi(Gamma) = sum_v 1/|Gamma_v| - sum_e 1/|Gamma_e|
#    computed from the fundamental domain with the mass formula
#        chi(Gamma) = -2^{-n} |zeta_F(-1)| (Np - 1) Phi(N^-) Psi(N^+).
#    The test cases cover split, inert and ramified primes, non-principal
#    primes, and Eichler orders of non-trivial level.
# 3. The examples of the article.
# 4. Reduction of random vertices and edges to the fundamental domain.

import sys
import time
import random
sys.path.insert(0, '.')
from btquotients_nf import BruhatTitsQuotientNF

x = polygen(QQ, 'x')


def ogg_genus(D, N):
    r"""
    Genus of the Shimura curve X_0^D(N) for N squarefree and coprime to D.
    """
    Phi = prod([p - 1 for p in D.prime_divisors()])
    Psi = prod([q + 1 for q in N.prime_divisors()])
    e2 = prod([1 - kronecker(-4, p) for p in D.prime_divisors()]) \
        * prod([1 + kronecker(-4, q) for q in N.prime_divisors()])
    e3 = prod([1 - kronecker(-3, p) for p in D.prime_divisors()]) \
        * prod([1 + kronecker(-3, q) for q in N.prime_divisors()])
    return 1 + Phi * Psi / 12 - e2 / 4 - e3 / 3


failures = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        failures.append(msg)


print("== 1. F = Q ==")
for (p, Nm, Np) in [(3, 2, 1), (3, 7, 1), (5, 2, 1), (5, 3, 1), (7, 2, 1),
                    (13, 19, 1), (3, 2 * 5 * 7, 1), (17, 3, 1), (2, 3, 1),
                    (2, 7, 1), (5, 2, 3), (5, 2, 7), (7, 2, 15), (2, 3, 5),
                    (11, 3, 7)]:
    X = BruhatTitsQuotientNF(p, Nm, Np)
    g = X.genus()
    ok = g == ogg_genus(ZZ(p * Nm), ZZ(Np))
    ok = ok and X.euler_characteristic() == X.expected_euler_characteristic()
    if Np == 1 and p != 2:
        Y = BruhatTitsQuotient(p, Nm)
        ok = ok and Y.genus() == g and Y.get_num_verts() == X.get_num_verts()
    check(ok, "p=%s N-=%s N+=%s: genus %s, %s vertices"
          % (p, Nm, Np, g, X.get_num_verts()))

print("== 2. totally real fields: Euler characteristic ==")
F.<w> = NumberField(x^2 - x - 1)
K.<s> = NumberField(x^2 - 10)
C.<c> = NumberField(x^3 - x^2 - 2*x + 1)
cases = [
    (F.ideal(-5*w + 2), 1, 1, "Q(sqrt5), N(p)=31"),
    (F.ideal(2), 1, 1, "Q(sqrt5), p=2 inert (f=2)"),
    (F.ideal(3), 1, 1, "Q(sqrt5), p=3 inert (f=2)"),
    (F.ideal(2*w - 1), 1, 1, "Q(sqrt5), p=(sqrt5) ramified (e=2)"),
    (F.ideal(-5*w + 2), 1, F.ideal(2), "Q(sqrt5), N(p)=31, N+=2"),
    (F.ideal(2), 1, F.ideal(-5*w + 2), "Q(sqrt5), p=2, N+ of norm 31"),
    (F.primes_above(11)[0], 6, 1, "Q(sqrt5), N(p)=11, N-=6"),
    (K.primes_above(3)[0], 1, 1, "Q(sqrt10), p|3 non-principal (d=2)"),
    (K.primes_above(2)[0], 1, 1, "Q(sqrt10), p|2 ramified, non-principal"),
    (K.primes_above(13)[0], 1, 1, "Q(sqrt10), p|13 non-principal"),
    (C.primes_above(13)[0], C.primes_above(7)[0], 1, "Q(zeta7)^+, N(p)=13"),
    (C.ideal(2), C.primes_above(7)[0], 1, "Q(zeta7)^+, p=2 inert (f=3)"),
]
# A cubic field with 2 = q^2 p, [O_F : Z[phi]] = 2 and class number 3
D.<t> = NumberField(x^3 - x^2 - 16*x + 8)
cases.append((D.ideal(2, t + 1), D.ideal(2, t^2/2 + t/2 - 4), 1,
              "cubic 4312, p|2 next to a ramified prime above 2"))
for P, Nm, Np, label in cases:
    X = BruhatTitsQuotientNF(P, Nm, Np)
    chi, chi0 = X.euler_characteristic(), X.expected_euler_characteristic()
    check(chi == chi0, "%s: genus %s, V=%s, E=%s, chi=%s (expected %s)"
          % (label, X.genus(), X.get_num_verts(), len(X.get_edge_list()),
             chi, chi0))

print("== 3. examples of the article ==")
Q97.<r> = QuadraticField(97)
X = BruhatTitsQuotientNF(Q97.ideal(10 - r), 1)
check((X.genus(), X.get_num_verts(), len(X.get_edge_list())) == (5, 8, 12),
      "Q(sqrt97), p=(10-sqrt97): genus 5, 8 vertices, 12 edges")
Q5.<r> = QuadraticField(5)
t = time.time()
X = BruhatTitsQuotientNF(Q5.ideal(3/2*r - 1/2), 21)
X.compute_quotient()
t = time.time() - t
check((X.genus(), X.get_num_verts(), len(X.get_edge_list())) == (65, 16, 80),
      "Q(sqrt5), N(p)=11, N-=21: genus 65, 16 vertices, 80 edges (%.1fs)" % t)
check(X.euler_characteristic() == X.expected_euler_characteristic(),
      "Q(sqrt5), N(p)=11, N-=21: Euler characteristic")

print("== 4. reduction to the fundamental domain ==")
T = X.get_tree()
rng = random.Random(int(1))
gens = X.get_nontorsion_generators()
ok = True
for _ in range(10):
    M = Matrix(Q5, 2, 2, [1, 0, rng.randint(0, int(11^15)), 11^15])
    v = T.vertex(M)
    g, wv = X.reduce_vertex(v)
    ok = ok and g.reduced_norm() == 1 and X._act(g, v) == wv.rep
    h = prod(rng.choice(gens) ** rng.choice([1, -1]) for _ in range(4))
    ok = ok and X.reduce_vertex(X._act(h, v))[1] is wv
    e = T.edge(M)
    ge, et = X.reduce_edge(e)
    ok = ok and X._act(ge, e, as_edge=True) == et.rep
check(ok, "random vertices/edges at distance 15 and their translates")

print()
print("all checks passed" if not failures else "%s FAILURES" % len(failures))
