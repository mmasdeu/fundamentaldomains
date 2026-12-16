r"""
Quotients of the Bruhat-Tits tree over totally real fields

This module extends :mod:`sage.modular.btquotients.btquotient`, which deals
with `p`-arithmetic subgroups of `\mathrm{SL}_2(\QQ_p)`, to the setting of
Masdeu-Torrents, *Fundamental domains for quaternionic `S`-arithmetic groups
over totally real fields*:

- `F` is a totally real number field and `\mathfrak{p}` is an arbitrary prime
  of `F` (any ramification index `e` and residue degree `f`);
- `B/F` is the totally definite quaternion algebra whose finite ramification
  is `\mathfrak{N}^-` (squarefree, coprime to `\mathfrak{p}`, with
  `\#\{\mathfrak{q} \mid \mathfrak{N}^-\} \equiv [F:\QQ] \pmod 2`);
- `R \subseteq B` is an Eichler `\mathcal{O}_F`-order of level
  `\mathfrak{N}^+`, coprime to `\mathfrak{p}\mathfrak{N}^-`;
- `\Gamma = R[1/\mathfrak{p}]^\times_1` acts on the Bruhat-Tits tree
  `\mathcal{T}_\mathfrak{p}` of `\mathrm{GL}_2(F_\mathfrak{p})` through a
  splitting `\iota\colon B_\mathfrak{p} \to M_2(F_\mathfrak{p})` with
  `\iota(R_\mathfrak{p}) = M_2(\mathcal{O}_{F_\mathfrak{p}})`.

The main class :class:`BruhatTitsQuotientNF` computes a fundamental domain for
this action and the quotient graph `\Gamma\backslash\mathcal{T}_\mathfrak{p}`.
It derives from :class:`~sage.modular.btquotients.btquotient.BruhatTitsQuotient`
and reuses its vertex/edge structures, graph and plotting code, so the
interface is the same. Everything is done with Sage and PARI: Magma is not
needed (the maximal order comes from PARI's ``alginit``, Eichler orders and
local splittings are computed here).

Conventions:

- Vertices and edges of `\mathcal{T}_\mathfrak{p}` are represented by
  `2\times 2` matrices with entries in `\mathcal{O}_F`, in the normal forms of
  :meth:`BruhatTitsTreeNF.vertex` and :meth:`BruhatTitsTreeNF.edge`. When
  `F_\mathfrak{p} = \QQ_p` the entries are rational integers.
- Elements of `\Gamma` are returned as quaternions `\gamma \in B` of reduced
  norm `1`. They have the shape `\gamma = x/\delta^t` with `x\in R`, where
  `\delta` generates `\mathfrak{p}^d` and `d` is the order of
  `\mathfrak{p}` in the class group of `F`.

EXAMPLES:

Over `\QQ` we recover the results of
:class:`~sage.modular.btquotients.btquotient.BruhatTitsQuotient`::

    sage: X = BruhatTitsQuotientNF(5, 13)
    sage: X.genus(), X.get_num_verts()
    (5, 2)

The example with `F=\QQ(\sqrt{5})` and a prime of norm `11` from the article::

    sage: x = polygen(QQ, 'x')
    sage: F.<r> = NumberField(x^2 - 5)
    sage: P = F.ideal(3/2*r - 1/2)
    sage: X = BruhatTitsQuotientNF(P, 21)      # long time
    sage: X.genus(), X.get_num_verts()         # long time
    (65, 16)

AUTHORS:

- Marc Masdeu and Eloi Torrents (2025): initial version, building on the
  `\QQ`-version by Cameron Franc and Marc Masdeu.
"""

# ****************************************************************************
#       Copyright (C) 2025-2026 Marc Masdeu and Eloi Torrents
#
#  SPDX-License-Identifier: GPL-3.0-or-later
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version. See the file LICENSE-GPL-3.0.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#  GNU General Public License for more details.
#
#                  https://www.gnu.org/licenses/
# ****************************************************************************

import random
from collections import deque

from sage.arith.functions import lcm
from sage.arith.misc import inverse_mod
from sage.matrix.constructor import Matrix
from sage.matrix.matrix_space import MatrixSpace
from sage.misc.cachefunc import cached_method
from sage.misc.lazy_import import lazy_import
from sage.misc.misc_c import prod
from sage.misc.verbose import verbose
from sage.modular.btquotients.btquotient import (BruhatTitsQuotient,
                                                 BruhatTitsTree, Edge, Vertex)
from sage.modules.free_module import VectorSpace
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject
from sage.structure.unique_representation import UniqueRepresentation

lazy_import('sage.algebras.quatalg.quaternion_algebra', 'QuaternionAlgebra')
lazy_import('sage.graphs.graph', 'Graph')
lazy_import('sage.libs.pari', 'pari')
lazy_import('sage.rings.number_field.number_field', 'NumberField')


class GenusBoundExceeded(RuntimeError):
    r"""
    Raised by :meth:`BruhatTitsQuotientNF.compute_quotient` when the genus of
    the partially computed quotient graph exceeds the requested bound.
    """
    pass


def _as_number_field_ideal(P):
    r"""
    Return ``P`` as a prime ideal of a number field.

    Rational primes are interpreted as ideals of the degree one number field
    `\QQ(a)`, `a = 1`, so that the whole module can treat `F=\QQ` uniformly.

    EXAMPLES::

        sage: from btquotients_nf import _as_number_field_ideal
        sage: _as_number_field_ideal(7)
        Fractional ideal (7)
    """
    if P in ZZ:
        x = PolynomialRing(QQ, 'x').gen()
        F = NumberField(x - 1, 'a')
        return F.ideal(ZZ(P))
    return P


###############################################################################
#  Local arithmetic at a prime
###############################################################################

class LocalPrimeData(SageObject):
    r"""
    Exact arithmetic in `\mathcal{O}_F` "modulo powers of a prime".

    It provides valuations, a uniformizer `\pi\in\mathcal{O}_F`, canonical
    representatives of `\mathcal{O}_{F,(\mathfrak{p})}/\mathfrak{p}^k` in
    `\mathcal{O}_F`, and an integral description of the abelian groups
    `\mathcal{O}_F/\mathfrak{p}^k`.

    When `e=f=1` (so that `F_\mathfrak{p}=\QQ_p`) the computations go through
    the ring homomorphism `\mathcal{O}_{F,(\mathfrak{p})} \to \ZZ/p^k\ZZ`, and
    the canonical representatives are integers in `[0,p^k)`; the uniformizer is
    then `\pi = p`. Otherwise the representatives are reduced with respect to
    a Hermite basis of `\mathfrak{p}^k`.

    EXAMPLES::

        sage: from btquotients_nf import LocalPrimeData
        sage: x = polygen(QQ, 'x')
        sage: F.<r> = NumberField(x^2 - 5)
        sage: L = LocalPrimeData(F.ideal(3/2*r - 1/2))
        sage: L.p, L.e, L.f, L.fast
        (11, 1, 1, True)
        sage: L.reduce(1/(r+1), 3) * (r + 1) - 1 in L.P^3
        True
        sage: L = LocalPrimeData(F.ideal(2))   # inert prime, residue field F_4
        sage: L.fast, len(L.residue_representatives())
        (False, 4)
    """
    def __init__(self, P):
        r"""
        Initialize ``self``.

        TESTS::

            sage: from btquotients_nf import LocalPrimeData
            sage: LocalPrimeData(QQ.ideal(5)) is not None   # not tested
        """
        self.P = P
        self.F = F = P.number_field()
        self.n = F.degree()
        self.p = ZZ(P.smallest_integer())
        self.e = ZZ(P.ramification_index())
        self.f = ZZ(P.residue_class_degree())
        self.q = self.p ** self.f
        self._ib = F.integral_basis()
        self._ib_inv = Matrix(QQ, [b.list() for b in self._ib]).inverse()
        self._hnf_cache = {}
        self._beta_cache = {}
        self._others = [Q for Q, _ in F.ideal(self.p).factor() if Q != P]
        # largest ramification index of the other primes above p
        self._e_others = max([ZZ(Q.ramification_index()) for Q in self._others], default=ZZ(1))
        # uniformizer
        if self.e == 1:
            self.pi = F(self.p)
        else:
            cands = list(P.gens_two())
            cands += [cands[0] + cands[1], cands[0] + 2 * cands[1]]
            self.pi = next(F(g) for g in cands if F(g).valuation(P) == 1)
        self.fast = self._setup_fast()

    def _repr_(self):
        r"""
        EXAMPLES::

            sage: from btquotients_nf import LocalPrimeData
            sage: LocalPrimeData(QuadraticField(5).ideal(2))
            Local data at Fractional ideal (2) (e = 1, f = 2)
        """
        return "Local data at %s (e = %s, f = %s)" % (self.P, self.e, self.f)

    # --- fast path: F_P = Q_p ------------------------------------------------

    def _setup_fast(self):
        r"""
        Set up the ring homomorphism `\mathcal{O}_{F,(\mathfrak{p})}\to\ZZ_p`
        when `e=f=1` and `p` does not divide `[\mathcal{O}_F:\ZZ[\alpha]]`.
        """
        if self.e != 1 or self.f != 1:
            return False
        F = self.F
        alpha = F.gen()
        fpol = alpha.minpoly()
        if any(c not in ZZ for c in fpol.list()):
            return False
        fpol = fpol.change_ring(ZZ)
        index2 = fpol.discriminant() / F.discriminant()
        if ZZ(index2) % self.p == 0:
            return False
        p = self.p
        roots = [ZZ(r) for r, _ in fpol.change_ring(GF(p)).roots()]
        roots = [r for r in roots if (alpha - r) in self.P]
        if len(roots) != 1:
            return False
        self._fpol = fpol
        self._dfpol = fpol.derivative()
        self._rho = roots[0]
        self._rho_prec = 1
        self._lift_rho(64)
        return True

    def _lift_rho(self, K):
        r"""
        Hensel-lift the root `\rho` of the defining polynomial to precision
        at least `p^K`.
        """
        if K <= self._rho_prec:
            return
        p = self.p
        k = self._rho_prec
        rho = self._rho
        while k < K:
            k = min(2 * k, K)
            mod = p ** k
            rho = (rho - self._fpol(rho) * inverse_mod(self._dfpol(rho), mod)) % mod
        self._rho = rho
        self._rho_prec = k

    def _phi_num(self, x, K):
        r"""
        For `x\in F`, return `(N, s, D')` with `x = N/(p^sD') \bmod p^K`.
        Here `N\in\ZZ` is the image of `x\cdot p^sD'` modulo `p^{K+s}`.
        """
        p = self.p
        c = x.list()
        D = lcm([ci.denominator() for ci in c])
        s = D.valuation(p)
        Dp = D // p ** s
        self._lift_rho(K + s)
        mod = p ** (K + s)
        rho = self._rho
        num = 0
        for ci in reversed(c):
            num = (num * rho + ZZ(ci * D)) % mod
        return num, s, Dp

    def phi(self, x, K):
        r"""
        Return the image of the `\mathfrak{p}`-integral element ``x`` in
        `\ZZ/p^K\ZZ`, as an integer in `[0,p^K)` (only when ``self.fast``).
        """
        if K <= 0:
            return ZZ(0)
        num, s, Dp = self._phi_num(x, K)
        p = self.p
        if s:
            if num % p ** s:
                raise ValueError("element is not integral at P")
            num //= p ** s
        mod = p ** K
        return (num * inverse_mod(Dp, mod)) % mod

    # --- valuations and reductions ------------------------------------------

    def val(self, x):
        r"""
        Return the `\mathfrak{p}`-adic valuation of ``x``.

        EXAMPLES::

            sage: from btquotients_nf import LocalPrimeData
            sage: F.<r> = QuadraticField(5)
            sage: L = LocalPrimeData(F.ideal(3/2*r - 1/2))
            sage: L.val(F(11)^3 / (r + 1)), L.val(0)
            (3, +Infinity)
        """
        if not x:
            return Infinity
        if x in QQ:
            return self.e * QQ(x).valuation(self.p)
        if self.fast:
            K = 64
            num, s, _ = self._phi_num(x, K)
            if num % self.p ** (K + s):
                return num.valuation(self.p) - s
        return ZZ(x.valuation(self.P))

    def _coords_ib(self, x):
        r"""
        Coordinates of ``x`` in the integral basis of `F` (rational vector).
        """
        return vector(QQ, x.list()) * self._ib_inv

    def _hnf(self, k):
        r"""
        Hermite normal form (rows) of `\mathfrak{p}^k` in integral-basis
        coordinates.
        """
        try:
            return self._hnf_cache[k]
        except KeyError:
            pass
        I = self.P ** k
        H = Matrix(ZZ, [self._coords_ib(b) for b in I.basis()]).echelon_form()
        self._hnf_cache[k] = H
        return H

    def _beta(self, k, S):
        r"""
        An element `\beta\in\mathcal{O}_F` with `\beta\equiv 1 \pmod{\mathfrak{p}^k}`
        and `\beta \equiv 0` modulo the `S`-th power of every other prime above `p`.
        """
        key = (k, S)
        try:
            return self._beta_cache[key]
        except KeyError:
            pass
        J = prod([Q ** S for Q in self._others], self.F.ideal(1))
        beta = 1 - (self.P ** k).element_1_mod(J)
        self._beta_cache[key] = beta
        return beta

    def reduce(self, x, k):
        r"""
        Return the canonical representative in `\mathcal{O}_F` of the
        `\mathfrak{p}`-integral element ``x`` modulo `\mathfrak{p}^k`.

        EXAMPLES::

            sage: from btquotients_nf import LocalPrimeData
            sage: F.<r> = QuadraticField(5)
            sage: L = LocalPrimeData(F.ideal(r))            # ramified prime
            sage: a = L.reduce(1/(r+3), 5); a
            ...
            sage: (a*(r+3) - 1).valuation(L.P) >= 5
            True
            sage: L.reduce(a + r^5, 5) == a
            True
        """
        F = self.F
        if k <= 0:
            return F(0)
        if self.fast:
            return F(self.phi(x, k))
        p = self.p
        c = self._coords_ib(x)
        D = lcm([ci.denominator() for ci in c])
        if D % p:
            pass
        else:
            # x*D is integral, so v_Q(x) >= -e(Q) v_p(D) at the other primes Q | p
            S = self._e_others * D.valuation(p) + 1
            x = x * self._beta(k, S)
            c = self._coords_ib(x)
            D = lcm([ci.denominator() for ci in c])
            if D % p == 0:
                raise ValueError("element is not integral at P")
        mod = p ** ((k + self.e - 1) // self.e)
        Dinv = inverse_mod(D, mod)
        ci = [(ZZ(a * D) * Dinv) % mod for a in c]
        H = self._hnf(k)
        for i in range(self.n):
            piv = H[i, i]
            qt = ci[i] // piv
            if qt:
                Hi = H.row(i)
                ci = [ci[j] - qt * Hi[j] for j in range(self.n)]
        return sum(a * b for a, b in zip(ci, self._ib))

    def inverse(self, x, k):
        r"""
        Return an element of `\mathcal{O}_F` inverse to the
        `\mathfrak{p}`-unit ``x`` modulo `\mathfrak{p}^k`.
        """
        if self.fast:
            return self.F(inverse_mod(self.phi(x, k), self.p ** k))
        x = self.reduce(x, k)
        r = self.F.ideal(x).element_1_mod(self.P ** k)
        return self.reduce(r / x, k)

    @cached_method
    def residue_representatives(self):
        r"""
        Canonical representatives in `\mathcal{O}_F` of the residue field,
        starting with `0`.
        """
        if self.fast:
            return [self.F(i) for i in range(self.p)]
        k = self.P.residue_field()
        reps = [self.reduce(self.F(k.lift(s)), 1) for s in k]
        reps.sort(key=lambda a: (a != 0, str(a)))
        return reps

    # --- O_F / P^K as an abelian group -------------------------------------

    def loc_coords(self, x, K):
        r"""
        Integer coordinates of the class of ``x`` in `\mathcal{O}_F/\mathfrak{p}^K`.
        Together with :meth:`loc_relations` this identifies
        `\mathcal{O}_F/\mathfrak{p}^K` with a quotient of some `\ZZ^r`.
        """
        if self.fast:
            return [self.phi(x, K)]
        return [ZZ(a) for a in self._coords_ib(self.reduce(x, K))]

    def loc_relations(self, K):
        r"""
        Integer generators for the relations of :meth:`loc_coords`.
        """
        if self.fast:
            return [[self.p ** K]]
        return [list(r) for r in self._hnf(K).rows()]

    def ideal_generators(self, h):
        r"""
        Generators of `\mathfrak{p}^h` as a `\ZZ`-module, modulo
        `\mathfrak{p}^K` for every `K`.
        """
        if self.fast:
            return [self.F(self.p) ** h]
        return list((self.P ** h).basis())

    def coord_rank(self):
        r"""
        Number of integer coordinates used by :meth:`loc_coords`.
        """
        return 1 if self.fast else self.n


###############################################################################
#  The Bruhat-Tits tree of GL_2(F_P)
###############################################################################

class BruhatTitsTreeNF(BruhatTitsTree):
    r"""
    The Bruhat-Tits tree of `\mathrm{GL}_2(F_\mathfrak{p})` for a prime
    `\mathfrak{p}` of a number field `F`.

    It is a `(N\mathfrak{p}+1)`-regular tree. Vertices are homothety classes
    of `\mathcal{O}_{F_\mathfrak{p}}`-lattices in `F_\mathfrak{p}^2`, encoded by
    matrices whose columns span the lattice, and identified with
    `\mathrm{GL}_2(F_\mathfrak{p})/F_\mathfrak{p}^\times\mathrm{GL}_2(\mathcal{O}_{F_\mathfrak{p}})`.
    Oriented edges are identified with
    `\mathrm{GL}_2(F_\mathfrak{p})/F_\mathfrak{p}^\times\Gamma_0(\mathfrak{p}\mathcal{O}_{F_\mathfrak{p}})`;
    the target of the edge represented by `M` is the vertex represented by `M`
    and its origin is the vertex represented by
    `M\left(\begin{smallmatrix}0&1\\ \pi&0\end{smallmatrix}\right)`.

    This class mirrors :class:`~sage.modular.btquotients.btquotient.BruhatTitsTree`
    (from which it inherits the combinatorial methods) and only replaces the
    normal forms, which here are computed in `\mathcal{O}_F`.

    INPUT:

    - ``P`` -- a prime ideal of a number field (or a rational prime)

    EXAMPLES::

        sage: from btquotients_nf import BruhatTitsTreeNF
        sage: F.<r> = QuadraticField(5)
        sage: T = BruhatTitsTreeNF(F.ideal(2)); T
        Bruhat-Tits tree for GL_2 of the completion of Number Field in r ... at Fractional ideal (2)
        sage: len(T.leaving_edges(1))
        5
        sage: v = T.vertex(Matrix(F, 2, 2, [r, 1, 3, 2*r]))
        sage: T.vertex(v * Matrix(F, 2, 2, [1, r, 0, 1])) == v
        True
        sage: all(T.origin(e) == T.vertex(1) for e in T.leaving_edges(1))
        True
        sage: all(T.opposite(T.opposite(e)) == e for e in T.leaving_edges(v))
        True
    """
    def __init__(self, P):
        r"""
        Initialize ``self``.

        TESTS::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: T = BruhatTitsTreeNF(QuadraticField(3).ideal(5))
            sage: TestSuite(T).run(skip=['_test_pickling'])   # not tested
        """
        P = _as_number_field_ideal(P)
        if not P.is_prime():
            raise ValueError("input must be a prime ideal")
        self._loc = LocalPrimeData(P)
        self._P = P
        self._F = P.number_field()
        self._pi = self._loc.pi
        # The inherited methods (origin, opposite) use self._p as uniformizer
        self._p = self._pi
        self._q = self._loc.q
        self._Mat_22 = MatrixSpace(self._F, 2, 2)
        self._mat_p001 = self._Mat_22([self._pi, 0, 0, 1])
        v0 = self._Mat_22(1)
        v0.set_immutable()
        self._v0 = v0

    def _repr_(self):
        r"""
        EXAMPLES::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: BruhatTitsTreeNF(7)
            Bruhat-Tits tree for GL_2 of the completion of Number Field in a with defining polynomial x - 1 at Fractional ideal (7)
        """
        return "Bruhat-Tits tree for GL_2 of the completion of %s at %s" % (self._F, self._P)

    def prime(self):
        r"""
        Return the prime ideal `\mathfrak{p}`.
        """
        return self._P

    def uniformizer(self):
        r"""
        Return the uniformizer `\pi\in\mathcal{O}_F` used in the normal forms.
        """
        return self._pi

    def _vals(self, M):
        loc = self._loc
        return [loc.val(a) for a in M.list()]

    def vertex(self, M):
        r"""
        Normalize a matrix to the corresponding vertex representative.

        The normal form is
        `\left(\begin{smallmatrix}\pi^a&0\\ r&\pi^b\end{smallmatrix}\right)`
        with `r` a canonical representative of
        `\mathcal{O}_{F_\mathfrak{p}}/\mathfrak{p}^b` and with
        `\min(a, b, v_\mathfrak{p}(r)) = 0`. Then `a+b` is the distance to the
        standard vertex `[\mathcal{O}_{F_\mathfrak{p}}^2]`.

        INPUT:

        - ``M`` -- an invertible `2\times 2` matrix over `F`

        OUTPUT: an immutable `2\times 2` matrix over `F`

        EXAMPLES::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: T = BruhatTitsTreeNF(5)
            sage: T.vertex(Matrix(QQ, 2, 2, [5, 3, 25, 2]))
            [1 0]
            [4 5]
        """
        loc = self._loc
        M = self._Mat_22(M)
        m00, m01, m10, m11 = M.list()
        v00, v01, v10, v11 = [loc.val(a) for a in (m00, m01, m10, m11)]
        if v01 < v00:
            m00, m01, m10, m11 = m01, m00, m11, m10
            v00, v01, v10, v11 = v01, v00, v11, v10
        vmin = min(v00, v10, v11)
        det = m00 * m11 - m01 * m10
        if not det:
            raise ValueError("matrix must be invertible")
        D = loc.val(det) - 2 * vmin
        a = v00 - vmin
        b = D - a
        pi = self._pi
        r = loc.reduce(pi ** a * m10 / m00, b)
        newM = self._Mat_22([pi ** a, 0, r, pi ** b])
        newM.set_immutable()
        return newM

    def edge(self, M):
        r"""
        Normalize a matrix to the corresponding edge representative.

        The normal forms are
        `\left(\begin{smallmatrix}\pi^a&0\\ r&\pi^b\end{smallmatrix}\right)`
        with `r` reduced modulo `\mathfrak{p}^{b+1}`, and
        `\left(\begin{smallmatrix}0&\pi^a\\ \pi^b&r\end{smallmatrix}\right)`
        with `r` reduced modulo `\mathfrak{p}^{b}`; in both cases the minimum
        of the valuations of the entries is `0`.

        INPUT:

        - ``M`` -- an invertible `2\times 2` matrix over `F`

        OUTPUT: an immutable `2\times 2` matrix over `F`

        EXAMPLES::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: T = BruhatTitsTreeNF(3)
            sage: T.edge(Matrix(QQ, 2, 2, [0, 3, 1, 0]))
            [0 3]
            [1 0]
        """
        loc = self._loc
        M = self._Mat_22(M)
        m00, m01, m10, m11 = M.list()
        v00, v01, v10, v11 = [loc.val(a) for a in (m00, m01, m10, m11)]
        vmin = min(v00, v01, v10, v11)
        det = m00 * m11 - m01 * m10
        if not det:
            raise ValueError("matrix must be invertible")
        D = loc.val(det) - 2 * vmin
        pi = self._pi
        if v00 <= v01:
            a = v00 - vmin
            b = D - a
            r = loc.reduce(pi ** a * m10 / m00, b + 1)
            newM = self._Mat_22([pi ** a, 0, r, pi ** b])
        else:
            a = v01 - vmin
            b = D - a
            r = loc.reduce(pi ** a * m11 / m01, b)
            newM = self._Mat_22([0, pi ** a, pi ** b, r])
        newM.set_immutable()
        return newM

    def edges_leaving_origin(self):
        r"""
        Return normalized representatives of the `N\mathfrak{p}+1` edges
        leaving the standard vertex.

        EXAMPLES::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: BruhatTitsTreeNF(2).edges_leaving_origin()
            [
            [0 1]  [2 0]  [0 1]
            [2 0], [0 1], [2 1]
            ]
        """
        try:
            return self._edges_leaving_origin
        except AttributeError:
            pi = self._pi
            E = [self.edge(self._Mat_22([0, -1, pi, 0]))]
            E.extend(self.edge(self._Mat_22([pi, s, 0, 1]))
                     for s in self._loc.residue_representatives())
            self._edges_leaving_origin = E
            return E

    def distance_to_origin(self, v):
        r"""
        Return the distance from the vertex ``v`` to the standard vertex.

        EXAMPLES::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: T = BruhatTitsTreeNF(3)
            sage: T.distance_to_origin(Matrix(QQ, 2, 2, [27, 1, 0, 1]))
            3
        """
        v = self.vertex(v)
        return ZZ(self._loc.val(v.determinant()))

    def vertex_path(self, v):
        r"""
        Return the geodesic from the standard vertex to the vertex ``v``.

        The vertex represented by
        `\left(\begin{smallmatrix}\pi^a&0\\ r&\pi^b\end{smallmatrix}\right)`
        (see :meth:`vertex`) is reached from the standard vertex by `a` steps
        towards the end `\infty` of the tree, followed by `b` steps determined
        by the `\pi`-adic digits `r = r_0 + r_1\pi + \cdots + r_{b-1}\pi^{b-1}`,
        with `r_i` in the set of :meth:`LocalPrimeData.residue_representatives`
        (and `r_0 \neq 0` if `a > 0`).

        OUTPUT: a pair ``(a, digits)``, where ``digits`` is the list of the
        indices of `r_0, \ldots, r_{b-1}` in the list of residue representatives

        EXAMPLES::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: T = BruhatTitsTreeNF(3)
            sage: T.vertex_path(Matrix(QQ, 2, 2, [1, 0, 21, 27]))
            (0, [0, 1, 2])
            sage: T.vertex_path(Matrix(QQ, 2, 2, [9, 0, 7, 9]))
            (2, [1, 2])
            sage: T.vertex_path(1)
            (0, [])
        """
        loc = self._loc
        v = self.vertex(v)
        a = ZZ(loc.val(v[0, 0]))
        b = ZZ(loc.val(v[1, 1]))
        reps = loc.residue_representatives()
        r = v[1, 0]
        digits = []
        for k in range(b, 0, -1):
            d = loc.reduce(r, 1)
            digits.append(reps.index(d))
            r = loc.reduce((r - d) / self._pi, k - 1)
        return a, digits

    def vertex_label(self, v, latex=False):
        r"""
        Return a short label for the vertex ``v``: the word
        `\infty^a r_0 r_1\cdots r_{b-1}` describing its geodesic from the
        standard vertex (see :meth:`vertex_path`), and `\emptyset` for the
        standard vertex. The digits `r_i` are written as the indices
        `0, 1, \ldots, N\mathfrak{p}-1` of the residue representatives,
        using the letters ``A``, ``B``, ... for the indices `10, 11, \ldots`.

        INPUT:

        - ``v`` -- a matrix representing a vertex
        - ``latex`` -- boolean (default: ``False``); whether to return LaTeX code

        EXAMPLES::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: T = BruhatTitsTreeNF(3)
            sage: T.vertex_label(Matrix(QQ, 2, 2, [1, 0, 21, 27]))
            '012'
            sage: T.vertex_label(Matrix(QQ, 2, 2, [9, 0, 7, 9]))
            '∞∞12'
            sage: T.vertex_label(Matrix(QQ, 2, 2, [9, 0, 7, 9]), latex=True)
            '\\infty^{2}\\mathrm{12}'
            sage: T.vertex_label(1, latex=True)
            '\\emptyset'
            sage: BruhatTitsTreeNF(11).vertex_label(Matrix(QQ, 2, 2, [1, 0, 10, 11]))
            'A'
        """
        a, digits = self.vertex_path(v)
        symbols = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        word = "".join(symbols[d] for d in digits)
        if latex:
            if a == 0 and not digits:
                return r"\emptyset"
            inf = "" if a == 0 else (r"\infty" if a == 1 else r"\infty^{%s}" % a)
            return inf + (r"\mathrm{%s}" % word if word else "")
        return "∞" * a + word

    def _vertex_from_columns(self, cols):
        r"""
        Return the normalized vertex attached to the lattice spanned by the
        `\mathfrak{p}`-integral columns ``cols`` (pairs of elements of `F`).
        """
        loc = self._loc
        cols = [c for c in cols if c[0] or c[1]]
        with_x = [c for c in cols if c[0]]
        piv = min(with_x, key=lambda c: loc.val(c[0]))
        x0, y0 = piv
        ys = [c[1] - c[0] / x0 * y0 for c in cols if c is not piv]
        ys = [y for y in ys if y]
        y1 = min(ys, key=loc.val)
        return self.vertex(self._Mat_22([x0, 0, y0, y1]))

    def _parent(self, v):
        r"""
        Return the neighbour of the normalized vertex ``v`` which is closer to
        the standard vertex.
        """
        D = self._loc.val(v.determinant())
        if D == 0:
            raise ValueError("the standard vertex has no parent")
        pk = self._pi ** (D - 1)
        cols = [(v[0, 0], v[1, 0]), (v[0, 1], v[1, 1]), (pk, 0), (0, pk)]
        return self._vertex_from_columns(cols)

    def find_path(self, v, boundary=None):
        r"""
        Compute the geodesic from ``v`` to a set of vertices ``boundary``.

        The set ``boundary`` is assumed to span a subtree containing the
        standard vertex. Then the geodesic from ``v`` to the standard vertex
        meets ``boundary`` for the first time at the vertex closest to ``v``.

        INPUT:

        - ``v`` -- a `2\times 2` matrix representing a vertex
        - ``boundary`` -- a dictionary whose keys are normalized vertices
          (default: only the standard vertex)

        OUTPUT:

        A pair ``(chain, b)``, where ``chain`` is the list of vertices from
        ``v`` (included) to the boundary (excluded), and ``b`` is the value
        of ``boundary`` at the first boundary vertex reached.

        EXAMPLES::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: T = BruhatTitsTreeNF(3)
            sage: chain, b = T.find_path(Matrix(QQ, 2, 2, [27, 1, 0, 1]))
            sage: len(chain), b
            (
                   [1 0]
            3,     [0 1]
            )
        """
        if boundary is None:
            boundary = {self._v0: self._v0}
        new_v = self.vertex(v)
        chain = []
        while new_v not in boundary:
            chain.append(new_v)
            new_v = self._parent(new_v)
        return chain, boundary[new_v]

    def find_containing_affinoid(self, z):
        r"""
        Not implemented for general number fields.

        TESTS::

            sage: from btquotients_nf import BruhatTitsTreeNF
            sage: BruhatTitsTreeNF(3).find_containing_affinoid(0)
            Traceback (most recent call last):
            ...
            NotImplementedError
        """
        raise NotImplementedError

    def find_covering(self, z1, z2, level=0):
        r"""
        Not implemented for general number fields.
        """
        raise NotImplementedError


###############################################################################
#  Local splittings of maximal orders
###############################################################################

class LocalSplitting(SageObject):
    r"""
    A splitting `\iota\colon B\otimes_F F_\mathfrak{q}\to M_2(F_\mathfrak{q})`
    with `\iota(R^{\max}\otimes\mathcal{O}_{F_\mathfrak{q}}) = M_2(\mathcal{O}_{F_\mathfrak{q}})`,
    known modulo `\mathfrak{q}^K` for a precision `K` that can be increased.

    The method: a random element of `R^{\max}` whose reduced characteristic
    polynomial has distinct roots modulo `\mathfrak{q}` gives an idempotent of
    `R^{\max}/\mathfrak{q}R^{\max}\cong M_2(\mathbb{F}_\mathfrak{q})`. We lift it
    to an idempotent `e_{11}` modulo `\mathfrak{q}^K` with Newton's iteration
    `e\mapsto 3e^2-2e^3`, and complete it to a system of matrix units
    `e_{11}, e_{12}, e_{21}, e_{22}`. Then
    `\iota(x)_{ij} = \mathrm{trd}(e_{1i}\,x\,e_{j1})`.
    Increasing the precision lifts the same data, so all the splittings
    computed are compatible.

    INPUT:

    - ``loc`` -- a :class:`LocalPrimeData` for a prime `\mathfrak{q}` not
      dividing the discriminant of `B`
    - ``basis`` -- a `\ZZ`-basis of a maximal order `R^{\max}`
    - ``coords`` -- a function giving the coordinates of an element of `B`
      in ``basis``
    - ``seed`` -- seed for the random choices (default: `0`)

    EXAMPLES::

        sage: from btquotients_nf import BruhatTitsQuotientNF
        sage: F.<r> = QuadraticField(5)
        sage: X = BruhatTitsQuotientNF(F.ideal(2), 1)
        sage: S = X._splitting
        sage: B = X.get_quaternion_algebra()
        sage: i, j, k = B.gens()
        sage: a, b = B.invariants()
        sage: I, J = S.iota(i, 10), S.iota(j, 10)
        sage: L = S.loc
        sage: all(L.val(c) >= 10 for c in (I*J + J*I).list())
        True
        sage: all(L.val(c) >= 10 for c in (I^2 - a).list() + (J^2 - b).list())
        True
    """
    def __init__(self, loc, basis, coords, seed=0):
        r"""
        Initialize ``self``.
        """
        self.loc = loc
        self.basis = list(basis)
        self.B = self.basis[0].parent()
        self._coords = coords
        self._rng = random.Random(int(seed))
        self.prec = 0
        self._init_mod_q()

    def _reduce_quat(self, x, K):
        r"""
        Reduce the element ``x`` of `R^{\max}` modulo `p^s R^{\max}`, where
        `p^s\in\mathfrak{q}^K`.
        """
        s = (K + self.loc.e - 1) // self.loc.e
        mod = self.loc.p ** s
        c = self._coords(x)
        return sum((ZZ(a) % mod) * b for a, b in zip(c, self.basis))

    def _in_qRmax(self, z):
        r"""
        Test whether ``z`` lies in `\mathfrak{q}R^{\max}` (uses that the trace
        form is unimodular at `\mathfrak{q}`).
        """
        loc = self.loc
        return all(loc.val((z * b).reduced_trace()) >= 1 for b in self.basis)

    def _init_mod_q(self):
        r"""
        Find the initial idempotent and the auxiliary elements `y, z`.
        """
        loc = self.loc
        k = loc.P.residue_field()
        Pk = PolynomialRing(k, 'T')
        T = Pk.gen()
        B = self.B
        one = B(1)
        n = len(self.basis)
        for _ in range(1000):
            x = sum(self._rng.randint(-2, 2) * b for b in self.basis)
            pol = T ** 2 - k(x.reduced_trace()) * T + k(x.reduced_norm())
            rts = [a for a, _ in pol.roots()]
            if len(rts) != 2:
                continue
            al, be = rts
            e = (x - loc.F(k.lift(be))) * loc.F(k.lift(1 / (al - be)))
            e = self._reduce_quat(e, 1)
            break
        else:
            raise RuntimeError("could not find an idempotent")
        self._e = e
        self.prec = 1
        f = one - e
        self._y = next(b for b in self.basis if not self._in_qRmax(e * b * f))
        self._z = next(b for b in self.basis if not self._in_qRmax(f * b * e))
        self._set_matrix_units(1)

    def _set_matrix_units(self, K):
        r"""
        Compute `e_{12}` and `e_{21}` from the current `e_{11}`.
        """
        loc = self.loc
        e = self._e
        f = 1 - e
        e12 = self._reduce_quat(e * self._y * f, K)
        w = self._reduce_quat(f * self._z * e, K)
        c = (e12 * w).reduced_trace()
        cinv = loc.inverse(c, K)
        self._e12 = e12
        self._e21 = self._reduce_quat(cinv * w, K)

    def set_precision(self, K):
        r"""
        Make sure that the splitting is known modulo `\mathfrak{q}^K`.
        """
        if K <= self.prec:
            return
        verbose("Lifting local splitting to precision %s" % K, level=2)
        e = self._e
        prec = self.prec
        while prec < K:
            prec = min(2 * prec, K)
            e2 = e * e
            e = self._reduce_quat(3 * e2 - 2 * e2 * e, K)
        self._e = e
        self._set_matrix_units(K)
        self.prec = K

    def iota(self, x, K=None):
        r"""
        Return `\iota(x)` modulo `\mathfrak{q}^K`, as a matrix over `F`.

        INPUT:

        - ``x`` -- an element of `R^{\max}\otimes\mathcal{O}_{F_\mathfrak{q}}`
        - ``K`` -- integer (default: current precision)
        """
        if K is None:
            K = self.prec
        self.set_precision(K)
        K = self.prec
        loc = self.loc
        e, e12, e21 = self._e, self._e12, self._e21
        xe = x * e
        xe21 = x * e21
        entries = [(e * xe).reduced_trace(), (e * xe21).reduced_trace(),
                   (e12 * xe).reduced_trace(), (e12 * xe21).reduced_trace()]
        return Matrix(loc.F, 2, 2, [loc.reduce(a, K) for a in entries])


###############################################################################
#  The quotient
###############################################################################

class BruhatTitsQuotientNF(BruhatTitsQuotient):
    r"""
    The quotient of the Bruhat-Tits tree of `\mathrm{GL}_2(F_\mathfrak{p})` by
    the group `\Gamma = R[1/\mathfrak{p}]^\times_1`.

    Here `F` is totally real, `B/F` is the totally definite quaternion algebra
    of discriminant `\mathfrak{N}^-`, and `R\subseteq B` is an Eichler order of
    level `\mathfrak{N}^+`.

    By the Cerednik-Drinfeld theorem, the quotient graph is the dual graph of
    the special fibre at `\mathfrak{p}` of the Shimura curve attached to the
    indefinite quaternion algebra of discriminant `\mathfrak{p}\mathfrak{N}^-`
    and an Eichler order of level `\mathfrak{N}^+`; in particular its first
    Betti number is the genus of that curve.

    INPUT:

    - ``P`` -- a prime ideal of a totally real field `F`, or a rational prime
      (for `F=\QQ`)
    - ``Nminus`` -- an ideal of `F` (or anything that generates one), the
      discriminant of `B`. It must be squarefree, coprime to `\mathfrak{p}`
      and have a number of prime factors with the same parity as `[F:\QQ]`.
    - ``Nplus`` -- an ideal of `F` coprime to `\mathfrak{p}\mathfrak{N}^-`
      (default: `1`), the level of `R`
    - ``seed`` -- integer (default: `0`) used for the random choices of the
      local splittings
    - ``neighbour`` -- a prime ideal `\mathfrak{q}` of `F` not dividing
      `\mathfrak{p}\mathfrak{N}^-\mathfrak{N}^+`, or ``None`` (default).
      If given, the maximal order computed by PARI is replaced by its
      `\mathfrak{q}`-neighbour (see :meth:`type_representatives`)

    .. NOTE::

        The group `\Gamma` depends on the choice of `R`: the conjugacy
        classes of Eichler `\mathcal{O}_F[1/\mathfrak{p}]`-orders of level
        `\mathfrak{N}^+` are in bijection with the group of
        :meth:`type_number` elements, and different classes may give
        non-isomorphic quotient graphs (with the same genus). The maximal
        order is computed by PARI with a fixed random seed, so the result is
        reproducible; the other classes are obtained with ``neighbour``.

    EXAMPLES::

        sage: X = BruhatTitsQuotientNF(13, 19)
        sage: X.genus()
        19
        sage: X.get_graph()
        Multi-graph on 4 vertices

    An example over `\QQ(\sqrt{97})` with a split prime above `3` and
    `\mathfrak{N}^-=\mathfrak{N}^+=1`::

        sage: F.<r> = QuadraticField(97)
        sage: P = F.ideal(10 - r)
        sage: X = BruhatTitsQuotientNF(P, 1)
        sage: X.genus(), X.get_num_verts()
        (5, 8)

    Non-principal primes, inert primes and ramified primes are allowed::

        sage: F.<r> = QuadraticField(10)
        sage: P = F.primes_above(3)[0]; P.is_principal()
        False
        sage: X = BruhatTitsQuotientNF(P, 1)
        sage: X.genus() >= 0
        True
        sage: F.<r> = QuadraticField(5)
        sage: BruhatTitsQuotientNF(F.ideal(2), 1).genus()      # inert prime
        0
        sage: BruhatTitsQuotientNF(F.ideal(r), 1).genus()      # ramified prime
        0
    """
    @staticmethod
    def __classcall__(cls, P, Nminus=1, Nplus=1, seed=0, neighbour=None):
        r"""
        Ensure uniqueness.

        EXAMPLES::

            sage: BruhatTitsQuotientNF(5, 13) is BruhatTitsQuotientNF(5, 13, 1)
            True
        """
        P = _as_number_field_ideal(P)
        F = P.number_field()
        Nminus = F.ideal(Nminus)
        Nplus = F.ideal(Nplus)
        if neighbour is not None:
            neighbour = F.ideal(neighbour)
        return UniqueRepresentation.__classcall__(cls, P, Nminus, Nplus,
                                                  int(seed), neighbour)

    def __init__(self, P, Nminus, Nplus, seed=0, neighbour=None):
        r"""
        Initialize ``self``.

        TESTS::

            sage: BruhatTitsQuotientNF(5, 6)
            Traceback (most recent call last):
            ...
            ValueError: there is no totally definite quaternion algebra ...
        """
        F = P.number_field()
        if not F.is_totally_real():
            raise ValueError("the base field must be totally real")
        if not P.is_prime():
            raise ValueError("P must be a prime ideal")
        if any(a > 1 for _, a in Nminus.factor()):
            raise ValueError("Nminus must be squarefree")
        if Nminus + P != F.ideal(1):
            raise ValueError("Nminus must be coprime to P")
        if (len(Nminus.factor()) + F.degree()) % 2:
            raise ValueError("there is no totally definite quaternion algebra "
                             "with discriminant %s" % Nminus)
        if Nplus + P * Nminus != F.ideal(1):
            raise ValueError("Nplus must be coprime to P*Nminus")
        if neighbour is not None:
            if not neighbour.is_prime():
                raise ValueError("neighbour must be a prime ideal")
            if neighbour + P * Nminus * Nplus != F.ideal(1):
                raise ValueError("neighbour must be coprime to P*Nminus*Nplus")
        self._neighbour = neighbour
        self._F = F
        self._P = P
        self._p = P
        self._Nminus = Nminus
        self._Nplus = Nplus
        self._seed = seed
        self._BT = BruhatTitsTreeNF(P)
        self._loc = self._BT._loc
        self._pi = self._loc.pi
        self._degree = F.degree()
        self._d = ZZ(F.class_group()(P).order()) if F.degree() > 1 else ZZ(1)
        self._delta = (P ** self._d).gens_reduced()[0]
        self._Mat_22 = MatrixSpace(F, 2, 2)
        self._cached_vertices = {}
        self._cached_edges = {}
        self._cached_equivalent = {}
        self._cached_paths = {}
        self._A_prec = -1
        self._init_order()

    # -------------------------------------------------------------------
    #  basic information
    # -------------------------------------------------------------------

    def _repr_(self):
        r"""
        EXAMPLES::

            sage: BruhatTitsQuotientNF(5, 13)
            Quotient of the Bruhat-Tits tree of GL_2 of the completion of
            Number Field in a with defining polynomial x - 1 at Fractional ideal (5)
            with discriminant Fractional ideal (13) and level Fractional ideal (1)
        """
        return ("Quotient of the Bruhat-Tits tree of GL_2 of the completion of "
                "%s at %s with discriminant %s and level %s"
                % (self._F, self._P, self._Nminus, self._Nplus))

    def _latex_(self):
        r"""
        EXAMPLES::

            sage: latex(BruhatTitsQuotientNF(5, 13))
            X(\mathfrak{N}^- = ..., \mathfrak{N}^+ = ...) \otimes_{F} F_{\mathfrak{p}}
        """
        from sage.misc.latex import latex
        return ("X(\\mathfrak{N}^- = %s, \\mathfrak{N}^+ = %s) \\otimes_{F} F_{\\mathfrak{p}}"
                % (latex(self._Nminus.gens_reduced()), latex(self._Nplus.gens_reduced())))

    def _cache_key(self):
        r"""
        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: X._cache_key() == BruhatTitsQuotientNF(5, 13)._cache_key()
            True
        """
        return hash((self._P, self._Nminus, self._Nplus, self._seed, self._neighbour))

    def __eq__(self, other):
        r"""
        EXAMPLES::

            sage: BruhatTitsQuotientNF(5, 13) == BruhatTitsQuotientNF(5, 13)
            True
        """
        if not isinstance(other, BruhatTitsQuotientNF):
            return False
        return ((self._P, self._Nminus, self._Nplus, self._neighbour)
                == (other._P, other._Nminus, other._Nplus, other._neighbour))

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return self._cache_key()

    def base_field(self):
        r"""
        Return the totally real field `F`.
        """
        return self._F

    def prime(self):
        r"""
        Return the prime `\mathfrak{p}`.

        EXAMPLES::

            sage: BruhatTitsQuotientNF(5, 13).prime()
            Fractional ideal (5)
        """
        return self._P

    def Nminus(self):
        r"""
        Return the discriminant `\mathfrak{N}^-` of `B`.
        """
        return self._Nminus

    def Nplus(self):
        r"""
        Return the level `\mathfrak{N}^+` of the Eichler order `R`.
        """
        return self._Nplus

    def level(self):
        r"""
        Return `\mathfrak{p}\mathfrak{N}^-`, the discriminant of the indefinite
        quaternion algebra of the corresponding Shimura curve.
        """
        return self._P * self._Nminus

    def get_tree(self):
        r"""
        Return the Bruhat-Tits tree `\mathcal{T}_\mathfrak{p}`.
        """
        return self._BT

    def class_number_data(self):
        r"""
        Return `(d, \delta)` where `d` is the order of `\mathfrak{p}` in the
        class group of `F` and `\delta` generates `\mathfrak{p}^d`.

        EXAMPLES::

            sage: F.<r> = QuadraticField(10)
            sage: X = BruhatTitsQuotientNF(F.primes_above(3)[0], 1)
            sage: d, delta = X.class_number_data(); d
            2
            sage: F.ideal(delta) == X.prime()^2
            True
        """
        return self._d, self._delta

    # -------------------------------------------------------------------
    #  orders
    # -------------------------------------------------------------------

    def _init_order(self):
        r"""
        Compute `B`, a maximal order (via PARI) and the Eichler order `R`.
        """
        F = self._F
        n = self._degree
        nf = F.pari_nf()
        PR = [Q.pari_prime() for Q, _ in self._Nminus.factor()]
        # alginit makes random choices, and different maximal orders may give
        # non-conjugate groups Gamma: fix PARI's random state, so that the
        # computation is reproducible
        state = pari.getrand()
        pari.setrand(1)
        try:
            al = pari.alginit(nf, [2, [PR, [1] * len(PR)], [1] * n], 'x')
        finally:
            pari.setrand(state)
        relpol = pari.algsplittingfield(al)[0]
        c0, c1, c2 = [F(c) for c in pari.Vecrev(relpol)]
        assert c2 == 1
        a = c1 ** 2 / 4 - c0
        b = F(pari.algb(al))
        B = QuaternionAlgebra(F, a, b)
        self._B = B

        def L_to_B(z):
            co = [F(c) for c in pari.Vecrev(z.lift())] + [F(0), F(0)]
            s, t = co[0], co[1]
            return s - t * c1 / 2, t

        def alg_to_B(v):
            s0, t0 = L_to_B(v[0])
            s1, t1 = L_to_B(v[1])
            # PARI writes elements as x0 + u*x1, with u = j
            return B([s0, t0, s1, -t1])

        dim = 4 * n
        Omax = []
        for c in range(dim):
            ec = pari.vector(dim, [1 if r == c else 0 for r in range(dim)]).Col()
            Omax.append(alg_to_B(pari.algbasistoalg(al, ec)))
        Omax = self._lll_reduce_basis(Omax)
        self._Omax_basis = Omax
        self._Omax_mat_inv = Matrix(QQ, [self._quat_to_Q(o) for o in Omax]).inverse()
        if self._neighbour is not None:
            Omax = self._lll_reduce_basis(self._neighbour_order(Omax, self._neighbour))
            self._Omax_basis = Omax
            self._Omax_mat_inv = Matrix(QQ, [self._quat_to_Q(o) for o in Omax]).inverse()
        # Eichler order of level Nplus
        R = Omax
        for Q, k in self._Nplus.factor():
            R = self._eichler_suborder(R, Q, k)
        if self._Nplus != F.ideal(1):
            R = self._lll_reduce_basis(R)
        self._O_basis = R
        self._O_mat_inv = Matrix(QQ, [self._quat_to_Q(o) for o in R]).inverse()
        # One in coordinates
        self._one = B(1)
        # Bilinear forms: M_l[j,k] = Tr_{F/Q}(alpha^l trd(b_j \bar b_k))
        alpha = F.gen()
        T = [[(bj * bk.conjugate()).reduced_trace() for bk in R] for bj in R]
        self._gram_parts = [Matrix(QQ, dim, dim, [(alpha ** l * T[j][k]).trace()
                                                  for j in range(dim) for k in range(dim)])
                            for l in range(n)]
        self._splitting = LocalSplitting(self._loc, Omax, self._coords_max,
                                         seed=self._seed)

    def _Q_to_quat(self, v):
        r"""
        Inverse of :meth:`_quat_to_Q`.
        """
        n = self._degree
        F = self._F
        a = F.gen()
        B = self._B
        c = [sum(v[t * n + l] * a ** l for l in range(n)) for t in range(4)]
        return B(c)

    def _neighbour_order(self, Omax, Q):
        r"""
        Return a `\ZZ`-basis of the `\mathfrak{q}`-neighbour of the maximal
        order with basis ``Omax``: the left order of the right ideal
        `I=\{x\in R^{\max} : \iota_\mathfrak{q}(x)\in\left(\begin{smallmatrix}
        \mathfrak{q}&\mathfrak{q}\\ * & *\end{smallmatrix}\right)\}`, of reduced
        norm `\mathfrak{q}`, computed as `\mathfrak{q}^{-1}I\bar I`.

        EXAMPLES::

            sage: x = polygen(QQ, 'x')
            sage: F.<a> = NumberField(x^4 - 5*x^2 + 5)
            sage: X = BruhatTitsQuotientNF(F.ideal(a), 1)
            sage: Q = X.type_representatives()[1]; Q.norm()
            4
            sage: Y = BruhatTitsQuotientNF(F.ideal(a), 1, neighbour=Q)
            sage: sorted([X.get_num_verts(), Y.get_num_verts()])     # long time
            [2, 6]
            sage: X.genus() == Y.genus() == 0                          # long time
            True
        """
        dim = len(Omax)
        locQ = LocalPrimeData(Q)
        spl = LocalSplitting(locQ, Omax, self._coords_max, seed=self._seed)
        r = locQ.coord_rank()
        rows = []
        for b in Omax:
            m = spl.iota(b, 1)
            rows.append(locQ.loc_coords(m[0, 0], 1) + locQ.loc_coords(m[0, 1], 1))
        rels = locQ.loc_relations(1)
        rels = [list(t) + [0] * r for t in rels] + [[0] * r + list(t) for t in rels]
        M = Matrix(ZZ, rows + rels)
        ker = M.left_kernel().basis_matrix()
        L = ker.matrix_from_columns(range(dim)).hermite_form(include_zero_rows=False)
        I = [sum(c * b for c, b in zip(row, Omax)) for row in L.rows()]
        assert len(I) == dim
        gens = [t * u * w.conjugate() for t in (Q ** -1).basis() for u in I for w in I]
        M = Matrix(QQ, [self._quat_to_Q(g) for g in gens])
        den = M.denominator()
        H = (den * M).change_ring(ZZ).hermite_form(include_zero_rows=False)
        O = [self._Q_to_quat(row / den) for row in H.rows()]
        assert len(O) == dim

        def disc(basis):
            return Matrix(QQ, dim, dim, [(u * w.conjugate()).reduced_trace().trace()
                                         for u in basis for w in basis]).det()
        assert disc(O) == disc(Omax)
        return O

    def _type_group(self):
        r"""
        Return the data describing the group that classifies the conjugacy
        classes of Eichler `\mathcal{O}_F[1/\mathfrak{p}]`-orders of level
        `\mathfrak{N}^+`: the quotient of the narrow class group of `F` by
        the squares and by the classes of the primes dividing
        `\mathfrak{p}\mathfrak{N}^-` and of the primes dividing
        `\mathfrak{N}^+` to an odd power (by strong approximation).

        OUTPUT: a function mapping an ideal to its class modulo squares (a
        vector over `\GF{2}`), and the subspace spanned by the relations.
        """
        F = self._F
        n = self._degree
        bnf = F.pari_bnf()
        bnr = pari.bnrinit(bnf, pari([1, [1] * n]))
        cyc = [ZZ(c) for c in bnr[4][1]]
        ev = [i for i, c in enumerate(cyc) if c % 2 == 0]
        V = VectorSpace(GF(2), len(ev))

        def cls(I):
            v = pari.bnrisprincipal(bnr, I.pari_hnf(), 0)
            return V([ZZ(v[i]) for i in ev])
        prs = [self._P] + [Q for Q, _ in self._Nminus.factor()]
        prs += [Q for Q, k in self._Nplus.factor() if k % 2]
        W = V.subspace([cls(Q) for Q in prs])
        return cls, V, W

    def type_number(self):
        r"""
        Return the number of conjugacy classes of Eichler
        `\mathcal{O}_F[1/\mathfrak{p}]`-orders of level `\mathfrak{N}^+` in
        `B`. When it is larger than `1`, the group `\Gamma`, and possibly the
        quotient graph, depend on the choice of `R`.

        EXAMPLES::

            sage: x = polygen(QQ, 'x')
            sage: F.<a> = NumberField(x^4 - 5*x^2 + 5)
            sage: BruhatTitsQuotientNF(F.ideal(a), 1).type_number()
            2
            sage: BruhatTitsQuotientNF(5, 13).type_number()
            1
        """
        if self._degree == 1:
            return 1
        cls, V, W = self._type_group()
        return 2 ** (V.dimension() - W.dimension())

    def type_representatives(self, bound=10000):
        r"""
        Return a list of primes `\mathfrak{q}` (with ``None`` for the class
        of ``self``) such that the orders obtained with ``neighbour`` equal to
        them represent all the conjugacy classes of Eichler
        `\mathcal{O}_F[1/\mathfrak{p}]`-orders of level `\mathfrak{N}^+`.

        EXAMPLES::

            sage: x = polygen(QQ, 'x')
            sage: F.<a> = NumberField(x^4 - 5*x^2 + 5)
            sage: X = BruhatTitsQuotientNF(F.ideal(a), 1)
            sage: [Q if Q is None else Q.norm() for Q in X.type_representatives()]
            [None, 4]
        """
        reps = [None]
        if self.type_number() == 1:
            return reps
        cls, V, W = self._type_group()
        seen = [V.zero()]
        bad = self._P * self._Nminus * self._Nplus
        # by Chebotarev, every coset of W contains the class of a prime
        for Q in self._F.primes_of_bounded_norm_iter(bound):
            if Q + bad != self._F.ideal(1):
                continue
            c = cls(Q)
            if any(c - r in W for r in seen):
                continue
            reps.append(Q)
            seen.append(c)
            if len(reps) == self.type_number():
                break
        return reps

    def _quat_to_Q(self, x):
        r"""
        Coordinates of ``x`` over `\QQ` in the basis
        `\{\alpha^l, \alpha^l i, \alpha^l j, \alpha^l k\}`.
        """
        n = self._degree
        out = []
        for c in x.coefficient_tuple():
            lst = c.list()
            out.extend(lst + [0] * (n - len(lst)))
        return out

    def _coords_max(self, x):
        r"""
        Coordinates of ``x`` in the basis of the maximal order.
        """
        return vector(QQ, self._quat_to_Q(x)) * self._Omax_mat_inv

    def _coords(self, x):
        r"""
        Coordinates of ``x`` in the basis of the Eichler order `R`.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: b = X.get_eichler_order_basis()
            sage: X._coords(b[2] - 3*b[0])
            (-3, 0, 1, 0)
        """
        return vector(QQ, self._quat_to_Q(x)) * self._O_mat_inv

    def _lll_reduce_basis(self, basis):
        r"""
        LLL-reduce a `\ZZ`-basis of a lattice in `B` with respect to
        `\mathrm{Tr}_{F/\QQ}\circ\mathrm{nrd}`.
        """
        dim = len(basis)
        G = Matrix(QQ, dim, dim, [(bj * bk.conjugate()).reduced_trace().trace()
                                  for bj in basis for bk in basis])
        den = G.denominator()
        U = (den * G).change_ring(ZZ).LLL_gram()
        return [sum(U[j, i] * basis[j] for j in range(dim)) for i in range(dim)]

    def _eichler_suborder(self, basis, Q, k):
        r"""
        Return a `\ZZ`-basis of
        `\{x\in\langle\mathrm{basis}\rangle : \iota_\mathfrak{q}(x)_{21}\in\mathfrak{q}^k\}`.
        """
        locQ = LocalPrimeData(Q)
        spl = LocalSplitting(locQ, self._Omax_basis, self._coords_max,
                             seed=self._seed)
        rows = [locQ.loc_coords(spl.iota(b, k)[1, 0], k) for b in basis]
        rels = locQ.loc_relations(k)
        M = Matrix(ZZ, rows + rels)
        ker = M.left_kernel().basis_matrix()
        L = ker.matrix_from_columns(range(len(basis))).hermite_form(include_zero_rows=False)
        return [sum(c * b for c, b in zip(row, basis)) for row in L.rows()]

    def get_quaternion_algebra(self):
        r"""
        Return the totally definite quaternion algebra `B`.

        EXAMPLES::

            sage: F.<r> = QuadraticField(5)
            sage: B = BruhatTitsQuotientNF(F.ideal(11).factor()[0][0], 21).get_quaternion_algebra()
            sage: B.ramified_primes()
            [Fractional ideal (3), Fractional ideal (7)]
            sage: B.is_totally_definite()
            True
        """
        return self._B

    def get_maximal_order_basis(self):
        r"""
        Return a `\ZZ`-basis of the maximal order `R^{\max}\supseteq R`.
        """
        return list(self._Omax_basis)

    def get_eichler_order_basis(self):
        r"""
        Return a `\ZZ`-basis of the Eichler order `R`.

        EXAMPLES::

            sage: F.<r> = QuadraticField(5)
            sage: X = BruhatTitsQuotientNF(F.ideal(2), 1, F.ideal(11).factor()[0][0])
            sage: Rb = X.get_eichler_order_basis(); len(Rb)
            8
            sage: Omax = X.get_maximal_order_basis()
            sage: Matrix([X._coords_max(b) for b in Rb]).det().abs()
            11
        """
        return list(self._O_basis)

    def get_eichler_order_quadmatrix(self):
        r"""
        Return the Gram matrix of `(x,y)\mapsto\mathrm{Tr}_{F/\QQ}\mathrm{trd}(x\bar y)`
        on the basis of `R`.
        """
        return self._gram_matrix(self._F(1))

    def _gram_matrix(self, mu):
        r"""
        Gram matrix of `(x,y)\mapsto\mathrm{Tr}_{F/\QQ}(\mu\,\mathrm{trd}(x\bar y))`
        on the basis of `R`.
        """
        c = mu.list()
        G = c[0] * self._gram_parts[0]
        for l in range(1, len(c)):
            if c[l]:
                G += c[l] * self._gram_parts[l]
        return G

    # -------------------------------------------------------------------
    #  the splitting at P
    # -------------------------------------------------------------------

    def _basis_images(self, K):
        r"""
        Return the images under `\iota` of the basis of `R` modulo
        `\mathfrak{p}^{K'}` for some `K'\ge K`, both as matrices over `F` and as
        an integer matrix whose rows are the coordinates of the four entries.
        """
        if K > self._A_prec:
            K = max(K + 4, self._A_prec)
            S = self._splitting
            S.set_precision(K)
            loc = self._loc
            mats = [S.iota(b, K) for b in self._O_basis]
            rows = [sum((loc.loc_coords(a, K) for a in m.list()), []) for m in mats]
            self._A_mats = mats
            self._A_int = Matrix(ZZ, rows)
            self._A_prec = K
        return self._A_mats, self._A_int

    def embed_quaternion(self, g, prec=None):
        r"""
        Return `\iota(g)` modulo `\mathfrak{p}^{\mathrm{prec}}`.

        INPUT:

        - ``g`` -- an element of `R\otimes\mathcal{O}_{F_\mathfrak{p}}`, either as
          a quaternion or as its vector of coordinates in the basis of `R`
        - ``prec`` -- integer (default: `10`)

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(7, 2)
            sage: B = X.get_quaternion_algebra()
            sage: i, j, k = B.gens()
            sage: a, b = B.invariants()
            sage: I, J = X.embed_quaternion(i), X.embed_quaternion(j)
            sage: L = X.get_tree()._loc
            sage: all(L.val(c) >= 10 for c in (I*J + J*I).list())
            True
            sage: all(L.val(c) >= 10 for c in (I*I - a).list())
            True
        """
        if prec is None:
            prec = 10
        if not hasattr(g, 'reduced_norm'):
            g = sum(a * b for a, b in zip(g, self._O_basis))
        return self._splitting.iota(g, prec)

    def _integral_multiple(self, gamma):
        r"""
        Return `(y, s)` with `y = p^s\gamma` an element of `R` given by its
        integer coordinates, `s\ge 0` minimal.
        """
        c = self._coords(gamma)
        den = lcm([a.denominator() for a in c])
        p = self._loc.p
        s = den.valuation(p)
        if den != p ** s:
            raise ValueError("element does not belong to R[1/P]")
        return [ZZ(a * p ** s) for a in c], s

    def _act(self, gamma, M, as_edge=False):
        r"""
        Return the normalized representative of `\gamma\cdot M`.

        INPUT:

        - ``gamma`` -- an element of `R[1/\mathfrak{p}]^\times`
        - ``M`` -- a matrix representing a vertex (or an edge)
        - ``as_edge`` -- boolean (default: ``False``)

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: v = X.get_tree().vertex(Matrix(QQ, 2, 2, [25, 0, 3, 1]))
            sage: g = X.get_nontorsion_generators()[0]
            sage: X._act(g^-1, X._act(g, v)) == v
            True
        """
        y, s = self._integral_multiple(gamma)
        loc = self._loc
        K = 2 * s * loc.e + loc.val(M.determinant()) + 3
        mats, _ = self._basis_images(K)
        X = sum((a * m for a, m in zip(y, mats) if a), self._Mat_22(0))
        N = X * M
        return self._BT.edge(N) if as_edge else self._BT.vertex(N)

    # -------------------------------------------------------------------
    #  Gamma-equivalence
    # -------------------------------------------------------------------

    def _find_lattice(self, u, v, as_edges, a=None, b=None):
        r"""
        Return the lattice `\Lambda_{u,v}` and its quadratic form.

        If `a = v_\mathfrak{p}(\det u)` and `b = v_\mathfrak{p}(\det v)` have the
        same parity, let `m=(a+b)/2`, `t=\lceil m/d\rceil` and `h = dt-m`. Then
        `\gamma\in\Gamma` satisfies `\gamma u = v` if and only if
        `\delta^t\gamma` belongs to

        .. MATH::

            \Lambda_{u,v} = \{x\in R : \iota(x)\in \mathfrak{p}^h\, v\,\Lambda_0\, u^*\},

        where `u^*` is the adjugate of `u` and `\Lambda_0 = M_2(\mathcal{O}_{F_\mathfrak{p}})`
        (vertices) or `\Lambda_0 = M_0(\mathfrak{p}\mathcal{O}_{F_\mathfrak{p}})` (edges).

        OUTPUT:

        A triple ``(L, G, t)``, where the rows of ``L`` are the coordinates in
        the basis of `R` of a `\ZZ`-basis of `\Lambda_{u,v}`, and ``G`` is the
        Gram matrix of `x\mapsto 2\mathrm{Tr}_{F/\QQ}(\mathrm{nrd}(x)/\delta^{2t})`
        on it (an even integral positive definite matrix).

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: v0 = X.get_tree().vertex(1)
            sage: L, G, t = X._find_lattice(v0, v0, False)
            sage: L == 1, t
            (True, 0)
        """
        loc = self._loc
        if a is None:
            a = loc.val(u.determinant())
        if b is None:
            b = loc.val(v.determinant())
        if (a + b) % 2:
            raise ValueError("vertices (or edges) at odd distance")
        m = (a + b) // 2
        d = self._d
        t = (m + d - 1) // d
        h = d * t - m
        K = h + a + b + 2
        _, A = self._basis_images(K)
        F = self._F
        ustar = u.adjugate()
        rk = loc.coord_rank()
        rows = []
        for pos in range(4):
            j, k = divmod(pos, 2)
            hh = h + 1 if (as_edges and pos == 2) else h
            for om in loc.ideal_generators(hh):
                E = self._Mat_22(0)
                E[j, k] = om
                X = v * E * ustar
                rows.append(sum((loc.loc_coords(x, K) for x in X.list()), []))
        for pos in range(4):
            for rel in loc.loc_relations(K):
                row = [0] * (4 * rk)
                row[pos * rk:(pos + 1) * rk] = rel
                rows.append(row)
        # Lambda_{u,v} = {x : x*A in span(rows)}. It is read off from the
        # Hermite form of [rows | 0 ; A | 1]: since the rows span a full rank
        # lattice in the first block, the last dim rows of the Hermite form
        # are (0 | basis of Lambda_{u,v}).
        dim = A.nrows()
        ncol = 4 * rk
        W = Matrix(ZZ, rows)
        top = W.augment(Matrix(ZZ, W.nrows(), dim))
        bot = A.augment(Matrix.identity(ZZ, dim))
        H = top.stack(bot).hermite_form(include_zero_rows=False)
        L = H.submatrix(ncol, ncol)
        G = self._integral_gram_matrix(L, self._delta ** (-2 * t))
        return L, G, t

    def _integral_gram_matrix(self, L, mu):
        r"""
        Return ``L * G * L^T``, where ``G`` is the Gram matrix of
        `(x,y)\mapsto\mathrm{Tr}_{F/\QQ}(\mu\,\mathrm{trd}(x\bar y))`, as an
        integer matrix (it must be integral).
        """
        try:
            parts, dparts = self._gram_parts_int
        except AttributeError:
            dparts = lcm([M.denominator() for M in self._gram_parts])
            parts = [(dparts * M).change_ring(ZZ) for M in self._gram_parts]
            self._gram_parts_int = parts, dparts
        c = mu.list()
        dmu = lcm([a.denominator() for a in c])
        Gint = sum((ZZ(a * dmu) * M for a, M in zip(c, parts) if a),
                   Matrix(ZZ, L.ncols(), L.ncols()))
        G = L * Gint * L.transpose()
        den = dmu * dparts
        if any(a % den for a in G.list()):
            raise RuntimeError("the quadratic form is not integral on the lattice")
        return (G / den).change_ring(ZZ)

    def _short_vectors(self, G, count):
        r"""
        Return the vectors ``x`` with ``x*G*x == 2n`` (up to sign if
        ``count`` is ``1``), where `n=[F:\QQ]`.
        """
        U = G.LLL_gram()
        G2 = U.transpose() * G * U
        bound = 2 * self._degree
        res = pari(G2).qfminim(bound, count, 0)
        if ZZ(res[0]) == 0:
            return []
        V = res[2].sage()
        out = []
        for col in V.columns():
            if col * G2 * col == bound:
                out.append(U * col)
        return out

    def _quaternion_from_lattice_vector(self, L, x, t):
        r"""
        Return the quaternion `(\sum_i x_i \ell_i)/\delta^t`.
        """
        c = x * L
        y = sum(a * b for a, b in zip(c, self._O_basis))
        return y / self._delta ** t

    def _are_equivalent(self, v1, v2, as_edges=False, twom=None,
                        check_parity=False):
        r"""
        Decide whether two vertices (or edges) are `\Gamma`-equivalent.

        INPUT:

        - ``v1``, ``v2`` -- normalized matrices representing vertices or edges
        - ``as_edges`` -- boolean (default: ``False``)
        - ``twom`` -- integer (default: ``None``); the sum of the valuations
          of the determinants of ``v1`` and ``v2``, if known

        OUTPUT:

        An element `\gamma\in\Gamma` with `\gamma\cdot v_1 = v_2`, or ``None``.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: T = X.get_tree()
            sage: v = T.vertex(Matrix(QQ, 2, 2, [125, 0, 7, 1]))
            sage: g, w = X.reduce_vertex(v)
            sage: h = X._are_equivalent(v, w.rep)
            sage: h.reduced_norm(), X._act(h, v) == w.rep
            (1, True)
        """
        key = (v1, v2, as_edges)
        try:
            return self._cached_equivalent[key]
        except KeyError:
            pass
        loc = self._loc
        a = loc.val(v1.determinant())
        b = loc.val(v2.determinant())
        if (a + b) % 2:
            self._cached_equivalent[key] = None
            return None
        L, G, t = self._find_lattice(v1, v2, as_edges, a, b)
        vecs = self._short_vectors(G, 2)
        ans = None
        if vecs:
            ans = self._quaternion_from_lattice_vector(L, vecs[0], t)
            assert ans.reduced_norm() == 1
        self._cached_equivalent[key] = ans
        return ans

    def _stabilizer(self, e, as_edge=True):
        r"""
        Return the stabilizer in `\Gamma` of a vertex or an edge.

        OUTPUT: the list of all elements of the (finite) stabilizer, including `\pm 1`

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(3, 2)
            sage: [len(X._stabilizer(v.rep, as_edge=False)) for v in X.get_vertex_list()]
            [24, 24]
        """
        L, G, t = self._find_lattice(e, e, as_edge)
        vecs = self._short_vectors(G, 10000)
        stab = []
        for x in vecs:
            g = self._quaternion_from_lattice_vector(L, x, t)
            stab.extend([g, -g])
        return stab

    def _find_equivalent_vertex(self, v0, V=None, valuation=None):
        r"""
        Find a vertex in ``V`` equivalent to ``v0``.

        OUTPUT:

        A pair ``(g, v)`` where ``v`` is a :class:`Vertex` in ``V`` and
        `g\in\Gamma` satisfies `g\cdot v_0 = ` ``v.rep``, or ``(None, None)``.
        """
        if V is None:
            V = self.get_vertex_list()
        if valuation is None:
            valuation = self._loc.val(v0.determinant())
        parity = valuation % 2
        for v in V:
            if v.parity != parity:
                continue
            g = self._are_equivalent(v0, v.rep, False, valuation + v.valuation)
            if g is not None:
                return g, v
        return None, None

    def _find_equivalent_edge(self, e0, E=None, valuation=None):
        r"""
        Find an edge in ``E`` equivalent to ``e0``.

        OUTPUT:

        A pair ``(g, e)`` where ``e`` is an :class:`Edge` in ``E`` and
        `g\in\Gamma` satisfies `g\cdot e_0 = ` ``e.rep``, or ``(None, None)``.
        """
        if valuation is None:
            valuation = self._loc.val(e0.determinant())
        parity = valuation % 2
        if E is None:
            E = self.get_edge_list() + [e.opposite for e in self.get_edge_list()]
        for e in E:
            if e.parity != parity:
                continue
            g = self._are_equivalent(e0, e.rep, True, valuation + e.valuation)
            if g is not None:
                return g, e
        return None, None

    # -------------------------------------------------------------------
    #  the fundamental domain
    # -------------------------------------------------------------------

    def compute_quotient(self, max_genus=None):
        r"""
        Compute a fundamental domain and the quotient graph.

        This is Algorithm 2 of the article: a breadth-first search in the tree
        starting at the standard vertex, keeping one representative of each
        `\Gamma`-orbit of vertices and edges, and recording the elements of
        `\Gamma` which identify the boundary of the fundamental domain.

        INPUT:

        - ``max_genus`` -- integer (default: ``None``); if given, stop as soon
          as the first Betti number of the partial quotient exceeds it, by
          raising :class:`GenusBoundExceeded`

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(7, 2*3*5)
            sage: X.compute_quotient(max_genus=2)
            Traceback (most recent call last):
            ...
            GenusBoundExceeded: the genus is larger than 2
            sage: X.compute_quotient(); X.genus()
            5
        """
        BT = self._BT
        loc = self._loc
        P = self._P
        one = self._one
        v0rep = BT.vertex(self._Mat_22(1))
        v0 = Vertex(P, 0, v0rep, determinant=self._F(1), valuation=0)
        V = deque([v0])
        S = Graph(0, multiedges=True, weighted=True)
        Sfun = Graph(0)
        S.add_vertex(v0.rep)
        S.set_vertex(v0.rep, v0)
        edge_list = []
        vertex_list = [v0]
        num_edges = 0
        genus = 0
        nontorsion_generators = []
        edge_relations = {}
        vertex_relations = {}
        while V:
            v = V.popleft()
            verbose('V = %s, E = %s, g = %s, pending = %s'
                    % (len(vertex_list), num_edges, genus, len(V)))
            for e in BT.leaving_edges(v.rep):
                edge_det = e.determinant()
                edge_valuation = loc.val(edge_det)
                g, e1 = self._find_equivalent_edge(e, v.leaving_edges,
                                                   valuation=edge_valuation)
                target = BT.target(e)
                if e1 is not None:  # the edge is old
                    e1.links.append(g)
                    edge_relations[e] = (g, e1)
                    if e1.parity == 0:
                        Sfun.add_edge(v.rep, target, label=e1.label)
                    else:
                        Sfun.add_edge(v.rep, target, label=e1.opposite.label)
                    Sfun.set_vertex(target, e1.target)
                    continue
                # the edge is new
                new_det = target.determinant()
                new_valuation = loc.val(new_det)
                g1, v1 = self._find_equivalent_vertex(target, V,
                                                      valuation=new_valuation)
                if v1 is None:
                    v1 = Vertex(P, len(vertex_list), target,
                                determinant=new_det, valuation=new_valuation)
                    vertex_list.append(v1)
                    V.append(v1)
                else:
                    nontorsion_generators.append(g1)
                    vertex_relations[target] = (g1, v1)
                    genus += 1
                    if max_genus is not None and genus > max_genus:
                        raise GenusBoundExceeded("the genus is larger than %s" % max_genus)
                new_e = Edge(P, num_edges, e, v, v1, determinant=edge_det,
                             valuation=edge_valuation)
                new_e.links.append(one)
                edge_relations[e] = (one, new_e)
                Sfun.add_edge(v.rep, target, label=num_edges)
                Sfun.set_vertex(target, v1)
                S.add_edge(v.rep, v1.rep, num_edges)
                S.set_vertex(v.rep, v)
                S.set_vertex(v1.rep, v1)
                opp = BT.opposite(e)
                new_e_opp = Edge(P, num_edges, opp, v1, v, opposite=new_e)
                new_e.opposite = new_e_opp
                if new_e.parity == 0:
                    edge_list.append(new_e)
                else:
                    edge_list.append(new_e_opp)
                v.leaving_edges.append(new_e)
                v.entering_edges.append(new_e_opp)
                v1.entering_edges.append(new_e)
                v1.leaving_edges.append(new_e_opp)
                num_edges += 1
        self._nontorsion_generators = nontorsion_generators
        self._boundary = {vv.rep: vv for vv in vertex_list}
        self._edge_list = edge_list
        self._vertex_list = vertex_list
        self._num_edges = num_edges
        self._edge_relations = edge_relations
        self._vertex_relations = vertex_relations
        self._S = S
        self._Sfun = Sfun

    def _compute_quotient(self, check=True):
        r"""
        Compute the quotient graph (see :meth:`compute_quotient`).
        """
        self.compute_quotient()

    def get_boundary_data(self):
        r"""
        Return the boundary data of the fundamental domain.

        OUTPUT:

        A pair of dictionaries ``(edge_relations, vertex_relations)``:

        - ``edge_relations`` maps each edge `e` of the tree leaving a vertex of
          the fundamental domain to a pair `(\gamma, \tilde e)`, where `\tilde e`
          is an :class:`Edge` of the quotient and `\gamma e = \tilde e`;
        - ``vertex_relations`` maps each vertex `w` of the tree adjacent to
          the fundamental domain, but not in it, which is the target of an
          edge of the fundamental domain, to a pair `(\gamma, \tilde v)` with
          `\gamma w = \tilde v`.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: E, V = X.get_boundary_data()
            sage: len(E), len(V)
            (12, 5)
        """
        try:
            return self._edge_relations, self._vertex_relations
        except AttributeError:
            self.compute_quotient()
            return self._edge_relations, self._vertex_relations

    def get_nontorsion_generators(self):
        r"""
        Return the elements of `\Gamma` which identify boundary vertices of the
        fundamental domain. Together with the vertex stabilizers they
        generate `\Gamma`.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: G = X.get_nontorsion_generators(); len(G)
            5
            sage: all(g.reduced_norm() == 1 for g in G)
            True
        """
        try:
            return list(self._nontorsion_generators)
        except AttributeError:
            self.compute_quotient()
            return list(self._nontorsion_generators)

    @cached_method
    def get_generators(self):
        r"""
        Return a list of generators of `\Gamma`: the elements gluing the
        boundary of the fundamental domain, and the vertex stabilizers.
        """
        ans = self.get_nontorsion_generators()
        for s in self.get_vertex_stabs():
            ans.extend(g for g in s if g != 1 and g != -1)
        return ans

    def get_vertex_stabs(self):
        r"""
        Return, for every vertex of the fundamental domain, the list of
        elements of its stabilizer in `\Gamma`.
        """
        try:
            return self._vertex_stabs
        except AttributeError:
            self._vertex_stabs = [self._stabilizer(v.rep, as_edge=False)
                                  for v in self.get_vertex_list()]
            return self._vertex_stabs

    def get_edge_stabilizers(self):
        r"""
        Return, for every edge of the quotient, the list of elements of its
        stabilizer in `\Gamma`.
        """
        try:
            return self._edge_stabs
        except AttributeError:
            self._edge_stabs = [self._stabilizer(e.rep, as_edge=True)
                                for e in self.get_edge_list()]
            return self._edge_stabs

    @cached_method
    def genus(self):
        r"""
        Return the first Betti number of the quotient graph.

        By the Cerednik-Drinfeld theorem this is the genus of the Shimura
        curve of discriminant `\mathfrak{p}\mathfrak{N}^-` and level
        `\mathfrak{N}^+`.

        EXAMPLES::

            sage: BruhatTitsQuotientNF(3, 2*5*7).genus()
            5
        """
        return self.genus_no_formula()

    def get_num_verts(self):
        r"""
        Return the number of vertices of the quotient graph.
        """
        return len(self.get_vertex_list())

    def get_num_edges(self):
        r"""
        Return the number of (unoriented) edges of the quotient graph.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: X.get_num_verts(), X.get_num_edges(), X.genus()
            (2, 6, 5)
        """
        return len(self.get_edge_list())

    def get_num_ordered_edges(self):
        r"""
        Return the number of oriented edges of the quotient graph.
        """
        return 2 * self.get_num_edges()

    def euler_characteristic(self):
        r"""
        Return the Euler-Poincare characteristic of `\Gamma`,

        .. MATH::

            \chi(\Gamma) = \sum_{v} \frac{1}{|\Gamma_v|} - \sum_{e} \frac{1}{|\Gamma_e|},

        where `v` and `e` run over the vertices and the (unoriented) edges of
        the quotient graph.

        It satisfies `\chi(\Gamma) = 2^{-n}\zeta_F(-1)(1-N\mathfrak{p})
        \prod_{\mathfrak{q}\mid\mathfrak{N}^-}(N\mathfrak{q}-1)
        \prod_{\mathfrak{q}^k\parallel\mathfrak{N}^+}N\mathfrak{q}^{k-1}(N\mathfrak{q}+1)`
        up to sign, see :meth:`expected_euler_characteristic`.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: X.euler_characteristic()
            -2
        """
        chi = sum(QQ(1) / len(s) for s in self.get_vertex_stabs())
        chi -= sum(QQ(1) / len(s) for s in self.get_edge_stabilizers())
        return chi

    def expected_euler_characteristic(self):
        r"""
        Return the Euler-Poincare characteristic of `\Gamma` predicted by the
        mass formula,

        .. MATH::

            \chi(\Gamma) = -\frac{|\zeta_F(-1)|}{2^{n}}\,(N\mathfrak{p}-1)\,
            \Phi(\mathfrak{N}^-)\,\Psi(\mathfrak{N}^+).

        This is independent of the computation of the fundamental domain and
        serves as a check.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: X.expected_euler_characteristic()
            -2
            sage: F.<r> = QuadraticField(5)
            sage: X = BruhatTitsQuotientNF(F.ideal(3/2*r - 1/2), 21)
            sage: X.expected_euler_characteristic() == X.euler_characteristic()  # long time
            True
        """
        F = self._F
        n = self._degree
        z = self._zeta_minus_one()
        Phi = prod([Q.norm() - 1 for Q, _ in self._Nminus.factor()], ZZ(1))
        Psi = prod([Q.norm() ** (k - 1) * (Q.norm() + 1)
                    for Q, k in self._Nplus.factor()], ZZ(1))
        return -abs(z) / 2 ** n * (self._P.norm() - 1) * Phi * Psi

    @cached_method
    def _zeta_minus_one(self):
        r"""
        Return `\zeta_F(-1)` (exactly, via the Siegel-Klingen theorem: it is a
        rational number whose denominator divides a computable bound).

        EXAMPLES::

            sage: BruhatTitsQuotientNF(5, 13)._zeta_minus_one()
            -1/12
            sage: F.<r> = QuadraticField(5)
            sage: BruhatTitsQuotientNF(F.ideal(2), 1)._zeta_minus_one()
            1/30
        """
        F = self._F
        if F.degree() == 1:
            return QQ(-1) / 12
        L = pari.lfuncreate(F.pari_polynomial())
        val = pari.lfun(L, -1, precision=256)
        return QQ(pari.bestappr(val, 10 ** 12))

    # -------------------------------------------------------------------
    #  reduction to the fundamental domain
    # -------------------------------------------------------------------

    def reduce_vertex(self, v):
        r"""
        Return a vertex of the fundamental domain equivalent to ``v``.

        This uses the boundary data and no lattice computation: if the
        geodesic from ``v`` to the fundamental domain has length `k`, the
        algorithm applies `k` boundary identifications.

        INPUT:

        - ``v`` -- a matrix representing a vertex of the tree

        OUTPUT:

        A pair ``(g, w)`` with ``w`` a :class:`Vertex` of the fundamental domain
        and `g\in\Gamma` such that `g\cdot v = ` ``w.rep``.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: T = X.get_tree()
            sage: v = T.vertex(Matrix(QQ, 2, 2, [5^6, 0, 1234, 1]))
            sage: g, w = X.reduce_vertex(v)
            sage: g.reduced_norm(), X._act(g, v) == w.rep
            (1, True)
        """
        BT = self._BT
        boundary = self.get_vertex_dict()
        edge_rel, vertex_rel = self.get_boundary_data()
        x = BT.vertex(v)
        g = self._one
        while True:
            chain, c = BT.find_path(x, boundary)
            if not chain:
                return g, c
            y1 = chain[-1]
            eps = BT.edge_between_vertices(c.rep, y1, normalized=True)
            gamma, et = edge_rel[eps]
            t = BT.target(et.rep)
            if t not in boundary:
                g1, _ = vertex_rel[t]
                gamma = g1 * gamma
            g = gamma * g
            x = self._act(gamma, x)

    def reduce_edge(self, e):
        r"""
        Return an edge of the quotient equivalent to ``e``.

        OUTPUT:

        A pair ``(g, et)`` with ``et`` an :class:`Edge` (an edge of the
        fundamental domain or the opposite of one) and `g\in\Gamma` such that
        `g\cdot e = ` ``et.rep``.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(5, 13)
            sage: T = X.get_tree()
            sage: e = T.edge(Matrix(QQ, 2, 2, [5^4, 0, 77, 1]))
            sage: g, et = X.reduce_edge(e)
            sage: X._act(g, e, as_edge=True) == et.rep
            True
        """
        BT = self._BT
        e = BT.edge(e)
        o = BT.origin(e)
        g, c = self.reduce_vertex(o)
        e1 = self._act(g, e, as_edge=True)
        edge_rel, _ = self.get_boundary_data()
        gamma, et = edge_rel[e1]
        return gamma * g, et

    def fundom_rep(self, v1):
        r"""
        Return the vertex of the fundamental domain equivalent to ``v1``.

        EXAMPLES::

            sage: X = BruhatTitsQuotientNF(3, 7)
            sage: X.fundom_rep(Matrix(QQ, 2, 2, [27, 0, 2, 1])) in X.get_vertex_list()
            True
        """
        return self.reduce_vertex(v1)[1]

    # -------------------------------------------------------------------
    #  not available in this generality
    # -------------------------------------------------------------------

    def _not_implemented(self, *args, **kwargs):
        raise NotImplementedError("not available for BruhatTitsQuotientNF")

    dimension_harmonic_cocycles = _not_implemented
    harmonic_cocycles = _not_implemented
    harmonic_cocycle_from_elliptic_curve = _not_implemented
    padic_automorphic_forms = _not_implemented
    get_embedding_matrix = _not_implemented
    get_embedding = _not_implemented
    get_extra_embedding_matrices = _not_implemented
    is_admissible = _not_implemented
    get_units_of_order = _not_implemented
    _get_Up_data = _not_implemented
    _get_hecke_data = _not_implemented
    _get_atkin_lehner_data = _not_implemented
    _compute_invariants = _not_implemented
