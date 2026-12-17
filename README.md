# Fundamental domains for quaternionic 𝔭-arithmetic groups over totally real fields

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25319110.svg)](https://doi.org/10.5281/zenodo.25319110)

Code and data for the article by Marc Masdeu and Eloi Torrents, *Fundamental
domains for quaternionic 𝔭-arithmetic groups over totally real fields*.

**Browse the data:** <https://mmasdeu.github.io/fundamentaldomains/>. It covers the
reduction graphs of all Shimura curves of genus ≤ 3 over totally real fields
(ℚ included),
at every prime where they have 𝔭-adic uniformization.

## btquotients_nf

SageMath implementation of the algorithms in the article: fundamental domains for
the action of `Γ = R[1/𝔭]^×_1` on the Bruhat–Tits tree of `GL_2(F_𝔭)`, where `F`
is totally real, `𝔭` is any prime of `F`, and `R` is an Eichler order of level
`𝔑⁺` in the totally definite quaternion algebra of discriminant `𝔑⁻`.

It extends `sage.modular.btquotients.btquotient`. `BruhatTitsQuotientNF`
subclasses `BruhatTitsQuotient` and keeps its interface (`genus`,
`get_graph`, `get_fundom_graph`, `plot`, `get_vertex_list`, stabilizers, ...).
It needs only Sage and PARI, not Magma. It has been tested with SageMath 10.6
(used for the computations of the article) and 10.9 (PARI 2.17.4).

```python
sage: from btquotients_nf import BruhatTitsQuotientNF
sage: F.<r> = QuadraticField(5)
sage: X = BruhatTitsQuotientNF(F.ideal(3/2*r - 1/2), 21)   # p, N^-, (N^+)
sage: X.genus(), X.get_num_verts(), X.get_num_edges()
(65, 16, 80)
sage: X.euler_characteristic() == X.expected_euler_characteristic()
True
sage: v = X.get_tree().vertex(Matrix(F, 2, 2, [11^5, 0, 1234, 1]))
sage: g, w = X.reduce_vertex(v)                 # g in Gamma maps v to w.rep
sage: g.reduced_norm(), X._act(g, v) == w.rep
(1, True)
```

Tests:

- `sage -t --long btquotients_nf.py` runs the doctests. If your `sage` has no `-t`,
  use `python3 -m sage.doctest --long btquotients_nf.py` with Sage's Python.
- `sage validate.sage` runs the consistency checks: agreement with Sage and
  Ogg's genus formula over `Q`, the mass formula for the Euler characteristic
  over several fields and prime types, and the examples of the article.

Tabulation of the 𝔭-adically uniformized Shimura curves of genus ≤ 3
(Section 5 of the article):

- `candidates.py`: the Selberg–Zograf bound and the list of candidate triples
  `(𝔭, 𝔑⁻, 𝔑⁺)` over a given field.
- `python3 fetch_fields.py [OUT]` downloads from the LMFDB the totally real
  fields within the discriminant bounds of Section 5.2 (degrees 1 to 9) and
  writes them to `data/fields.json`.
- `sage tabulate.sage data/fields.json OUTDIR [G] [NCPUS]`: lists the candidates
  over every field of `fields.json`, up to automorphisms of `F`, and runs
  `compute_quotient(max_genus=G)` on each of them.
- `sage rerun_bad.sage OUTDIR [G] [NCPUS] [TIMEOUT] [STACK_GB]` recomputes the
  candidates that ended in an error (PARI stack overflow) or a timeout, with a
  larger PARI stack; `sage rerun_bad.sage OUTDIR --merge` merges the new rows.
- `sage summarize.sage OUTDIR 3` prints Table 2 and writes `genus_le_3.jsonl`;
  `sage compare_voight.sage shimbound-tables.txt genus_le_3.jsonl data/fields.json`
  compares it with Voight's list of Shimura curves of genus ≤ 2.
- `check_signatures.m` (Magma) checks the curves where we differ from Voight,
  and `check_norm_one_genus.m` computes the genus of the norm-one group from
  Magma's group of units of totally positive norm.
- `sage export_graphs.sage [IN] [OUT] [NCPUS] [STACK_GB]` recomputes the quotient
  graphs of the triples of genus ≤ 3, with the orders of the stabilizers of
  their vertices and edges, and writes `data/graphs_genus_le_3.jsonl` and
  `data/type_numbers.json` in their final form (rows in the order of
  `genus_le_3.jsonl`). It takes about 6.5 core-hours, and can be resumed.
  Running it on a finished output only rewrites it, so
  `sage export_graphs.sage data/genus_le_3.jsonl data/graphs_genus_le_3.jsonl`
  leaves the published file unchanged.
- `sage paper_checks.sage [data]` checks every number stated in Section 5 of the
  article against the files in `data/` (field counts, candidates and running
  times, Table 2, the test with several primes for the same curve, the type
  numbers, the comparison of the two types, and the comparison with Sage over
  `Q`). It takes less than a minute.
- `python3 docs/build_data.py` writes `docs/data.json`, the data of the website
  (`docs/index.html`, served by GitHub Pages from the `docs` directory).
- `timing.sage` produces the timing figure, and `sage figures.sage [OUTDIR]` draws
  the other figures of Section 4 as TikZ pictures. Vertices are labelled by
  `BruhatTitsTreeNF.vertex_label`: the word `∞^a r_0 r_1 ... r_{b-1}` of the
  geodesic from the standard vertex.

Data (`data/`): `fields.json` is the list of fields used;
`genus_le_3.jsonl` has one row per triple whose quotient has
genus ≤ 3 (field, ideals, genus, numbers of vertices and edges, Euler
characteristic); `graphs_genus_le_3.jsonl` has the same rows together with the
quotient graphs: `vertices` (stabilizer order `stab`, including −1, and the
valuation `val` of the determinant of the representative) and `edges`
(endpoints `s`, `t` and stabilizer order `stab`).

The group `Γ` depends on the choice of the Eichler order `R`. Its conjugacy
classes over `O_F[1/𝔭]` are indexed by the narrow class group of `F` modulo
squares and the classes of the primes dividing `𝔭𝔑⁻` (and those dividing `𝔑⁺`
to an odd power). For 67 of the 1015 triples there are two classes, and the two
groups give different quotient graphs, with the same genus and Euler
characteristic. `types` contains the graph of each class (a single one when
`type_number` is 1), and `neighbour` is the prime used to obtain it (see
`type_representatives`); `vertices`, `edges`, `num_vertices` and `num_edges` are
those of the first class.
`type_numbers.json` lists the number of classes for every triple. The maximal
order is computed by PARI with a fixed random seed, so the computations are
reproducible with a given version of Sage and PARI (the data were computed
with SageMath 10.6). With other versions the order may be replaced by a
conjugate one, and the graphs come out isomorphic, possibly with another
numbering of the vertices and the two parities exchanged. In the tabulation
run, the order depended on PARI's random state. For the 67 triples with two
classes `tabulated_size` records the size of the graph found
then; it is always one of the graphs in `types`.
`all_candidates.jsonl.gz` has the 17828 candidates with their
status (`computed` or `genus_exceeds_bound`) and running times. The full run took
about 95 core-hours.

## Citation

Version 1.0.0, which accompanies the article, is archived at Zenodo:
M. Masdeu and E. Torrents, *Fundamental domains for quaternionic 𝔭-arithmetic
groups over totally real fields: code and data*, version 1.0.0,
[doi:10.5281/zenodo.25319110](https://doi.org/10.5281/zenodo.25319110).
See also `CITATION.cff`.

## License

Copyright © 2025–2026 Marc Masdeu and Eloi Torrents.

The scripts, the data and the website in this repository are released under
the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/)
(CC BY 4.0); see `LICENSE`. If you use them, please cite the article.

The module `btquotients_nf.py` builds on, and subclasses, the module
`sage.modular.btquotients` of SageMath (GPL-2.0-or-later). It is released under
the GNU General Public License, version 3 or later (GPL-3.0-or-later); see
`LICENSE-GPL-3.0`.
