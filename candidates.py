r"""
Candidates for p-adically uniformizable Shimura curves of small genus.

For a totally real field `F` of degree `n` the Shimura curve
`X = X_{\mathfrak{p}\mathfrak{N}^-,\mathfrak{N}^+}` has area

.. MATH::

    A = \frac{4}{(2\pi)^{2n}} d_F^{3/2}\zeta_F(2)\Phi(\mathfrak{p}\mathfrak{N}^-)\Psi(\mathfrak{N}^+),

and the Selberg-Zograf bound `A < \frac{64}{3}(g+1)` gives

.. MATH::

    C_F\,\Phi(\mathfrak{p})\,\Phi(\mathfrak{N}^-)\,\Psi(\mathfrak{N}^+) < g + 1,
    \qquad C_F = \frac{3}{16}\frac{d_F^{3/2}\zeta_F(2)}{(2\pi)^{2n}}.

:func:`candidates` lists every triple `(\mathfrak{p},\mathfrak{N}^-,\mathfrak{N}^+)`
satisfying this inequality, where `\mathfrak{N}^-` is squarefree with a number
of prime factors of the parity of `n` (so that the definite algebra of
discriminant `\mathfrak{N}^-` exists), and `\mathfrak{p}\nmid\mathfrak{N}^-`,
`\mathfrak{N}^+` is coprime to `\mathfrak{p}\mathfrak{N}^-`. No condition is
imposed on the prime `\mathfrak{p}`.
"""
from sage.all import ZZ, pari, prod, pi, RealField, prime_range


def zeta2_lower_bound(F, X=10**4, prec=128):
    r"""
    Return the partial Euler product of `\zeta_F(2)` over the primes of norm at
    most ``X``. Every Euler factor is larger than `1`, so this is a lower bound
    for `\zeta_F(2)`; using it in `C_F` can only enlarge the list of candidates.
    """
    R = RealField(prec)
    z = R(1)
    for p in prime_range(X + 1):
        for Q, _ in F.ideal(p).factor():
            Nq = Q.norm()
            if Nq <= X:
                z *= 1 / (1 - R(Nq) ** -2)
    return z


def C_F(F, prec=128, exact_max_degree=5):
    r"""
    Return the constant `C_F` (as a real number).

    For fields of degree at most ``exact_max_degree``, `\zeta_F(2)` is computed
    with PARI. For larger degrees (where the discriminants are large and
    ``lfun`` is expensive) it is replaced by the lower bound
    :func:`zeta2_lower_bound`, so the returned value is a lower bound for `C_F`.
    """
    R = RealField(prec)
    n = F.degree()
    if n == 1:
        z2 = R(pi) ** 2 / 6
    elif n <= exact_max_degree:
        L = pari.lfuncreate(F.pari_polynomial())
        z2 = R(pari.lfun(L, 2, precision=prec))
    else:
        z2 = zeta2_lower_bound(F, prec=prec)
    d = R(F.discriminant().abs())
    return R(3) / 16 * d ** R(1.5) * z2 / (2 * R(pi)) ** (2 * n)


def Phi(I):
    return prod([Q.norm() - 1 for Q, _ in I.factor()], ZZ(1))


def Psi(I):
    return prod([Q.norm() ** (k - 1) * (Q.norm() + 1) for Q, k in I.factor()], ZZ(1))


def candidates(F, g=3, CF=None):
    r"""
    Return the list of triples ``(P, Nminus, Nplus)`` with
    ``CF * Phi(P) * Phi(Nminus) * Psi(Nplus) < g + 1``.
    """
    if CF is None:
        CF = C_F(F)
    n = F.degree()
    X = (g + 1) / CF          # Phi(P) * Phi(N^-) * Psi(N^+) < X
    if X <= 1:
        return []
    primes = F.primes_of_bounded_norm(int(X.floor()) + 2)
    out = []
    one = F.ideal(1)
    all_ideals = [I for Is in F.ideals_of_bdd_norm(int(X.floor())).values() for I in Is]
    for Nplus in all_ideals:
        psi = Psi(Nplus)
        if psi >= X:
            continue
        for P in primes:
            phip = P.norm() - 1
            if phip * psi >= X:
                continue
            if Nplus + P != one:
                continue
            bound = X / (phip * psi)     # Phi(N^-) < bound
            qs = [Q for Q in primes if Q.norm() - 1 < bound and Q != P
                  and Nplus + Q == one]
            for S in _squarefree_products(qs, bound):
                if (len(S) + n) % 2:
                    continue
                Nminus = prod(S, one)
                out.append((P, Nminus, Nplus))
    return out


def _squarefree_products(qs, bound):
    r"""
    Subsets ``S`` of ``qs`` with ``prod(Nq - 1) < bound``.
    """
    qs = sorted(qs, key=lambda Q: Q.norm())
    res = []

    def rec(i, cur, val):
        res.append(list(cur))
        for j in range(i, len(qs)):
            v = val * (qs[j].norm() - 1)
            if v >= bound:
                break
            cur.append(qs[j])
            rec(j + 1, cur, v)
            cur.pop()
    rec(0, [], ZZ(1))
    return res
