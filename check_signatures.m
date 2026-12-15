// Independent check of the genus of some Shimura curves X_0^D(1) with Magma.
// Run with:  magma -b check_signatures.m
//
// For each field F and discriminant D, build the quaternion algebra ramified
// at D and at all real places but the first, and print the signature of the
// Fuchsian group attached to a maximal order (genus first).
//
// Warning: Magma's FuchsianGroup(O) is the image of the units of O of totally
// positive reduced norm, modulo O_F^*. It contains the image of the norm-one
// group O^1 (used in the article and by Voight) with index
// [O_{F,+}^* : O_F^{*2}], restricted to norms of units of O. For the field
// of discriminant 2296 this index is 2: Magma reports area 41/6 and genus 1,
// while O^1 has area 41/3 (Shimizu) and genus 2 (our computation). The same
// happens for Q(sqrt2, sqrt11) (d_F = 30976): Magma gives signature
// (0; 2^5, 3^8, 8), the index 2 subgroup O^1 has genus 2. For d_F = 30972
// there are no totally positive non-square units, and Magma gives
// (2; 2^2, 3^18), genus 2, as we do. These three curves are missing from
// Voight's list of Shimura curves of genus <= 2. For the control cases
// below there is no difference and the genera agree.

R<x> := PolynomialRing(Rationals());

procedure Check(f, Dgens, label)
    F<a> := NumberField(f);
    Z := Integers(F);
    D := ideal<Z | [F!g : g in Dgens]>;
    inf := RealPlaces(F);
    B := QuaternionAlgebra(D, inf[2..#inf]);
    O := MaximalOrder(B);
    G := FuchsianGroup(O);
    printf "%o: N(D) = %o, signature %o\n", label, Norm(D), Signature(G);
end procedure;

// Disputed curve: d_F = 2296, D = product of the two primes above 2.
F<a> := NumberField(x^3 - x^2 - 14*x - 14);
P2 := [p[1] : p in Factorization(2*Integers(F))];
D := P2[1] * P2[2];
B := QuaternionAlgebra(D, RealPlaces(F)[2..3]);
G := FuchsianGroup(MaximalOrder(B));
printf "d_F = 2296, N(D) = %o: signature %o\n", Norm(D), Signature(G);

// The two quartic curves missing from Voight's list: D = a prime of norm 2.
F<a> := NumberField(x^4 - x^3 - 7*x^2 + 6);
P := [p[1] : p in Factorization(2*Integers(F)) | Norm(p[1]) eq 2 and p[2] eq 2][1];
G := FuchsianGroup(MaximalOrder(QuaternionAlgebra(P, RealPlaces(F)[2..4])));
printf "d_F = 30972, N(D) = 2: signature %o\n", Signature(G);
F<a> := NumberField(x^4 - 12*x^2 + 25);
P := Factorization(2*Integers(F))[1][1];
G := FuchsianGroup(MaximalOrder(QuaternionAlgebra(P, RealPlaces(F)[2..4])));
printf "d_F = 30976, N(D) = 2: signature %o\n", Signature(G);

// Control cases, where our computation agrees with Voight's list.
// Q(sqrt13), D = (6): genus 1 in Voight's online data and ours.
Check(x^2 - x - 3, [6], "Q(sqrt13), D = (6)");
// Q(sqrt5), D = (-5 phi + 2) of norm 31: genus 1 (Section 4 of the article).
K<phi> := NumberField(x^2 - x - 1);
B := QuaternionAlgebra(ideal<Integers(K) | -5*phi + 2>, RealPlaces(K)[2..2]);
printf "Q(sqrt5), N(D) = 31: signature %o\n", Signature(FuchsianGroup(MaximalOrder(B)));
// Q(sqrt97), D = (10 - sqrt97) of norm 3: genus 5 (Section 4 of the article).
L<s> := NumberField(x^2 - 97);
B := QuaternionAlgebra(ideal<Integers(L) | 10 - s>, RealPlaces(L)[2..2]);
printf "Q(sqrt97), N(D) = 3: signature %o\n", Signature(FuchsianGroup(MaximalOrder(B)));
quit;
