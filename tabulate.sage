# Tabulate p-adically uniformizable Shimura curves of genus <= G.
#
# Usage:  sage tabulate.sage FIELDS.json OUTDIR [G] [NCPUS]
#
# FIELDS.json is a dictionary {degree: [{"label", "coeffs", "disc_abs"}, ...]}.
# The list used for the article is data/fields.json, downloaded from the LMFDB
# (which is complete for totally real fields in these ranges) by
# fetch_fields.py.
#
# Phase 1 (parallel over fields): every triple (P, N^-, N^+) satisfying the
# Selberg-Zograf inequality C_F Phi(P) Phi(N^-) Psi(N^+) < G + 1 is listed
# (candidates.py), and triples are identified up to Aut(F).
# Phase 2 (parallel over chunks of candidates): the quotient of the
# Bruhat-Tits tree is computed with BruhatTitsQuotientNF, stopping as soon as
# the genus exceeds G. For curves of genus <= G, the Euler characteristic of
# the fundamental domain is compared with the mass formula.
#
# Output: OUTDIR/candidates/<label>.jsonl and OUTDIR/results/<label>_<k>.jsonl.
# Existing output files are not recomputed, so the run can be resumed.

import sys
import os
import json
import time
sys.path.insert(0, '.')
from btquotients_nf import BruhatTitsQuotientNF, GenusBoundExceeded
from candidates import candidates, C_F, Phi, Psi
from cysignals.alarm import alarm, cancel_alarm, AlarmInterrupt

fields_file = sys.argv[1]
outdir = sys.argv[2]
G = int(sys.argv[3]) if len(sys.argv) > 3 else 3
NCPUS = int(sys.argv[4]) if len(sys.argv) > 4 else 6
TIMEOUT = 3600
CHUNK = 10
cand_dir = os.path.join(outdir, "candidates")
res_dir = os.path.join(outdir, "results")
os.makedirs(cand_dir, exist_ok=True)
os.makedirs(res_dir, exist_ok=True)
x = polygen(QQ, 'x')


def _to_json(o):
    if o in ZZ:
        return int(o)
    return float(o)


def write_jsonl(fname, rows):
    with open(fname + ".tmp", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=_to_json) + "\n")
    os.rename(fname + ".tmp", fname)


def make_field(coeffs):
    return NumberField(sum(ZZ(c) * x**i for i, c in enumerate(coeffs)), 'phi')


def ideal_key(I):
    return str(I.pari_hnf())


def ideal_data(I):
    return {"norm": int(I.norm()),
            "gens": [str(g) for g in I.gens()],
            "generators": [str(g) for g in I.gens_reduced()]}


def ideal_from_data(F, d):
    return F.ideal([F(sage_eval(s, locals={'phi': F.gen()})) for s in d["gens"]])


def orbit_key(auts, P, Nm, Np):
    keys = []
    for s in auts:
        sP, sNm, sNp = [I.number_field().ideal([s(g) for g in I.gens()])
                        for I in (P, Nm, Np)]
        keys.append((ideal_key(sP), ideal_key(sNm), ideal_key(sNp)))
    return min(keys)


# ---------------------------------------------------------------- phase 1

def field_candidates(rec):
    label = rec["label"]
    fname = os.path.join(cand_dir, label + ".jsonl")
    if os.path.exists(fname):
        return label, None
    F = make_field(rec["coeffs"])
    CF = C_F(F)
    cands = candidates(F, g=G, CF=CF)
    auts = F.automorphisms() if cands else []
    reps = {}
    for P, Nm, Np in cands:
        k = orbit_key(auts, P, Nm, Np)
        if k not in reps:
            reps[k] = [P, Nm, Np, 0]
        reps[k][3] += 1
    rows = []
    for P, Nm, Np, orbit in reps.values():
        rows.append({"label": label, "coeffs": rec["coeffs"],
                     "disc": int(F.discriminant()), "degree": int(F.degree()),
                     "class_number": int(F.class_number()),
                     "num_automorphisms": len(auts), "C_F": float(CF),
                     "bound_value": float(CF * Phi(P) * Phi(Nm) * Psi(Np)),
                     "P": ideal_data(P), "e": int(P.ramification_index()),
                     "f": int(P.residue_class_degree()),
                     "Nminus": ideal_data(Nm), "Nplus": ideal_data(Np),
                     "orbit_size": int(orbit)})
    write_jsonl(fname, rows)
    return label, len(rows)


@parallel(ncpus=NCPUS)
def run_phase1(rec_json):
    return field_candidates(json.loads(rec_json))


# ---------------------------------------------------------------- phase 2

def compute_one(r):
    F = make_field(r["coeffs"])
    P, Nm, Np = [ideal_from_data(F, r[k]) for k in ("P", "Nminus", "Nplus")]
    r = dict(r)
    t = time.time()
    try:
        alarm(TIMEOUT)
        X = BruhatTitsQuotientNF(P, Nm, Np)
        X.compute_quotient(max_genus=G)
        cancel_alarm()
        r.update({"status": "computed", "genus": int(X.genus()),
                  "num_vertices": int(X.get_num_verts()),
                  "num_edges": int(X.get_num_edges())})
        try:
            alarm(TIMEOUT)
            chi = X.euler_characteristic()
            chi0 = X.expected_euler_characteristic()
            cancel_alarm()
            r["euler_check"] = bool(chi == chi0)
            r["euler_characteristic"] = str(chi)
        except AlarmInterrupt:
            r["euler_check"] = None
    except GenusBoundExceeded:
        cancel_alarm()
        r.update({"status": "genus_exceeds_bound"})
    except AlarmInterrupt:
        r.update({"status": "timeout"})
    except Exception as e:
        cancel_alarm()
        r.update({"status": "error", "error": repr(e)[:300]})
    r["time"] = round(time.time() - t, 2)
    return r


@parallel(ncpus=NCPUS)
def run_phase2(name, rows_json):
    fname = os.path.join(res_dir, name + ".jsonl")
    if os.path.exists(fname):
        return name, None
    rows = [compute_one(r) for r in json.loads(rows_json)]
    write_jsonl(fname, rows)
    return name, len(rows)


fields = json.load(open(fields_file))
todo = [rec for n in sorted(fields, key=int) for rec in fields[n]]
todo.sort(key=lambda r: (len(r["coeffs"]), r["disc_abs"]))
print("phase 1: %s fields" % len(todo), flush=True)
t0 = time.time()
for _, res in run_phase1([json.dumps(r) for r in todo]):
    if res is not None and res[1]:
        print("%6.0fs" % (time.time() - t0), res, flush=True)
# chunks are named <label>_<k>, so that reruns with other field lists reuse them
chunks = []
ncand = 0
for rec in todo:
    fname = os.path.join(cand_dir, rec["label"] + ".jsonl")
    rows = [json.loads(l) for l in open(fname)]
    ncand += len(rows)
    for i, k in enumerate(range(0, len(rows), CHUNK)):
        chunks.append((rec["label"] + "_%04d" % i, json.dumps(rows[k:k + CHUNK])))
print("phase 2: %s candidates, %s chunks" % (ncand, len(chunks)), flush=True)
done = 0
for _, res in run_phase2(chunks):
    done += 1
    if done % 50 == 0:
        print("%6.0fs  %s/%s chunks" % (time.time() - t0, done, len(chunks)), flush=True)
# Phase 3: recompute serially the candidates whose computation raised an
# error (typically a transient PARI stack overflow in a worker).
import glob
for fname in sorted(glob.glob(os.path.join(res_dir, "*.jsonl"))):
    rows = [json.loads(l) for l in open(fname)]
    if not any(r["status"] == "error" for r in rows):
        continue
    new_rows = []
    for r in rows:
        if r["status"] == "error":
            r0 = {k: v for k, v in r.items() if k not in ("status", "error", "time")}
            r = compute_one(r0)
            print("recomputed", r["label"], r["P"]["norm"], r["Nminus"]["norm"],
                  r["Nplus"]["norm"], r["status"], r.get("genus"), flush=True)
        new_rows.append(r)
    write_jsonl(fname, new_rows)
print("finished in %.0fs" % (time.time() - t0), flush=True)
