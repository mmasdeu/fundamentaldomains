"""Build docs/data.json, the data of the website, from data/graphs_genus_le_3.jsonl.

Usage (from the directory code/):  python3 docs/build_data.py

Each record of data.json describes one triple (p, N^-, N^+) whose quotient
Gamma \\ T_p has genus <= 3:

  f    LMFDB label of F           c    coefficients of its defining polynomial
  n    degree, d discriminant, h class number
  P    [norm, generator(s), e, f] of the prime p
  Nm   [norm, generator(s)] of N^-     Np  [norm, generator(s)] of N^+
  g    genus,  chi  Euler characteristic of Gamma (with -1 in Gamma)
  cv   index of the curve X_{pN^-, N^+} (several triples may give the same curve)
  V    vertices: [|Gamma_v|, v_p(det)]   E  edges: [source, target, |Gamma_e|]
  nv   1 if the curve is missing from Voight's list of curves of genus <= 2
  ty   type number: the number of conjugacy classes of Eichler O_F[1/p]-orders
       of level N^+ (Cl^+(F) modulo squares and the classes of the primes
       dividing pN^- and of those dividing N^+ to an odd power). When it is
       2, Gamma depends on the choice of R
  G    when ty > 1: the graphs of all the types, as a list of [V, E, q], where
       q is the norm of the prime used to obtain the order (0 for the order
       computed by PARI); V and E above are those of the first one
  t    running time of the computation of the quotient, in seconds
"""
import json
import re

SRC = "data/graphs_genus_le_3.jsonl"
OUT = "docs/data.json"

# curves of genus 2 found in the article that are not in Voight's list
NOT_IN_VOIGHT = {"3.3.2296.1", "4.4.30972.1", "4.4.30976.1"}


def pretty(s):
    """'1/2*phi^2 + 3*phi' -> '1/2a^2 + 3a' (a = root of the LMFDB polynomial)."""
    s = s.replace("phi", "a").replace("*", "")
    return re.sub(r"\s+", " ", s)


def ideal(d):
    gens = d["generators"] if d["generators"] else d["gens"]
    return [d["norm"], ", ".join(pretty(g) for g in gens)]


rows = [json.loads(line) for line in open(SRC)]
TYPES = {json.dumps(t[:4]): t[4] for t in json.load(open("data/type_numbers.json"))}
key = lambda r: (r["degree"], r["disc"], r["label"], r["genus"],
                 r["P"]["norm"], r["Nminus"]["norm"], r["Nplus"]["norm"])
rows.sort(key=key)
curves = {}
out = []
for r in rows:
    ck = json.dumps(r["curve_key"])
    cv = curves.setdefault(ck, len(curves))
    nv = int(r["label"] in NOT_IN_VOIGHT and r["genus"] == 2
             and r["Nplus"]["norm"] == 1)
    out.append({
        "f": r["label"], "c": r["coeffs"], "n": r["degree"], "d": r["disc"],
        "h": r["class_number"],
        "P": ideal(r["P"]) + [r["e"], r["f"]],
        "Nm": ideal(r["Nminus"]), "Np": ideal(r["Nplus"]),
        "g": r["genus"], "chi": r["euler_characteristic"], "cv": cv,
        "V": [[v["stab"], v["val"]] for v in r["vertices"]],
        "E": [[e["s"], e["t"], e["stab"]] for e in r["edges"]],
        "nv": nv, "t": r["time"],
        "ty": r["type_number"],
    })
    assert r["type_number"] == TYPES[json.dumps([r["label"], r["P"]["gens"],
                                                r["Nminus"]["gens"], r["Nplus"]["gens"]])]
    if r["type_number"] > 1:
        out[-1]["G"] = [[[[v["stab"], v["val"]] for v in g["vertices"]],
                         [[e["s"], e["t"], e["stab"]] for e in g["edges"]],
                         g["neighbour"]["norm"] if g["neighbour"] else 0]
                        for g in r["types"]]
    assert len(out[-1]["V"]) == r["num_vertices"]
    assert len(out[-1]["E"]) == r["num_edges"]
    assert len(out[-1]["E"]) - len(out[-1]["V"]) + 1 == r["genus"]
with open(OUT, "w") as fh:
    fh.write("[\n" + ",\n".join(json.dumps(o, separators=(",", ":")) for o in out)
             + "\n]\n")
print(len(out), "triples,", len(curves), "curves,",
      sum(o["nv"] for o in out), "triples flagged as not in Voight's list")
