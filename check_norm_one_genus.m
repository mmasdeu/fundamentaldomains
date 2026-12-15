// Genus of the norm-one group O^1 for the two curves of Section 5 where
// Magma's FuchsianGroup(O) (units of totally positive norm modulo O_F^*)
// contains the image of O^1 with index 2.
//
// Let G+ = FuchsianGroup(O) and G1 the image of O^1. The covering
// X_1 -> X_+ has degree 2 and is branched exactly at the cone points whose
// elliptic generator g has nrd(g) not a square in O_F^*. Riemann-Hurwitz:
//     2 g(X_1) - 2 = 2 (2 g(X_+) - 2) + b,   b = number of branched points.
// Run with:  magma -b check_norm_one_genus.m

R<x> := PolynomialRing(Rationals());

// root of a word that is a proper power: returns the root and the exponent
function ProperPower(seq)
    L := #seq;
    for e in Reverse(Divisors(L)) do
        if e gt 1 then
            l := L div e;
            if &and[seq[i] eq seq[((i-1) mod l) + 1] : i in [1..L]] then
                return seq[1..l], e;
            end if;
        end if;
    end for;
    return seq, 1;
end function;

procedure NormOneGenus(B, label)
    O := MaximalOrder(B);
    G := FuchsianGroup(O);
    sig := Signature(G);
    U, m := Group(G);
    F := BaseRing(B);
    nonsq := #[i : i in [1..Ngens(U)] | not IsSquare(F!Norm(Quaternion(m(U.i))))];
    // every cone point gives a relator w^k = 1 with k > 1
    ell := [];
    for r in Relations(U) do
        w := LHS(r) * RHS(r)^-1;
        root, k := ProperPower(Eltseq(w));
        if k gt 1 then
            q := Quaternion(m(U!root));
            Append(~ell, <k, IsSquare(F!Norm(q))>);
        end if;
    end for;
    g := sig[1];
    printf "%o: signature of G+ %o; generators with non-square norm: %o\n", label, sig, nonsq;
    printf "  elliptic classes from the relators <order, norm is a square>: %o\n", ell;
    ok := Sort([e[1] : e in ell]) eq Sort(sig[2]);
    printf "  orders match the signature: %o\n", ok;
    if ok then
        if nonsq eq 0 then
            printf "  G+ = image of O^1: genus %o\n", g;
        else
            b := #[e : e in ell | not e[2]];
            printf "  branched points b = %o; genus of O^1: %o\n", b, (2*(2*g-2) + b + 2) div 2;
        end if;
    end if;
end procedure;

F<a> := NumberField(x^3 - x^2 - 14*x - 14);
P2 := [p[1] : p in Factorization(2*Integers(F))];
NormOneGenus(QuaternionAlgebra(P2[1]*P2[2], RealPlaces(F)[2..3]), "d_F = 2296");

F<a> := NumberField(x^4 - 12*x^2 + 25);
P := Factorization(2*Integers(F))[1][1];
NormOneGenus(QuaternionAlgebra(P, RealPlaces(F)[2..4]), "d_F = 30976");

F<a> := NumberField(x^4 - x^3 - 7*x^2 + 6);
P := [p[1] : p in Factorization(2*Integers(F)) | Norm(p[1]) eq 2 and p[2] eq 2][1];
NormOneGenus(QuaternionAlgebra(P, RealPlaces(F)[2..4]), "d_F = 30972 (control)");
quit;
