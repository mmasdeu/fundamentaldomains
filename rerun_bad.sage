# Recompute the candidates of a tabulate.sage run that ended with status
# 'error' (typically a PARI stack overflow) or 'timeout', with a larger PARI
# stack and a longer time limit.
#
# Usage:
#     sage rerun_bad.sage OUTDIR [G] [NCPUS] [TIMEOUT] [STACK_GB]     compute
#     sage rerun_bad.sage OUTDIR --merge                               merge
#
# The first form writes the new rows to OUTDIR/rerun.jsonl (it does not touch
# OUTDIR/results, so it can run while tabulate.sage is still running). The
# second form replaces the corresponding rows of OUTDIR/results/*.jsonl.

import sys
import os
import glob
import json
import time
sys.path.insert(0, '.')
from btquotients_nf import BruhatTitsQuotientNF, GenusBoundExceeded
from cysignals.alarm import alarm, cancel_alarm, AlarmInterrupt

outdir = sys.argv[1]
res_dir = os.path.join(outdir, "results")
rerun_file = os.path.join(outdir, "rerun.jsonl")
x = polygen(QQ, 'x')


def row_key(r):
    return json.dumps([r["label"], r["P"]["gens"], r["Nminus"]["gens"], r["Nplus"]["gens"]])


def _to_json(o):
    if o in ZZ:
        return int(o)
    return float(o)


if len(sys.argv) > 2 and sys.argv[2] == "--merge":
    new = {row_key(r): r for r in map(json.loads, open(rerun_file))}
    for fname in sorted(glob.glob(os.path.join(res_dir, "*.jsonl"))):
        rows = [json.loads(l) for l in open(fname)]
        if not any(row_key(r) in new for r in rows):
            continue
        rows = [new.get(row_key(r), r) for r in rows]
        with open(fname + ".tmp", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, default=_to_json) + "\n")
        os.rename(fname + ".tmp", fname)
        print("merged into", fname)
    sys.exit(0)

G = int(sys.argv[2]) if len(sys.argv) > 2 else 3
NCPUS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
TIMEOUT = int(sys.argv[4]) if len(sys.argv) > 4 else 12 * 3600
STACK = int(sys.argv[5]) if len(sys.argv) > 5 else 16


def ideal_from_data(F, d):
    return F.ideal([F(sage_eval(s, locals={'phi': F.gen()})) for s in d["gens"]])


@parallel(ncpus=NCPUS)
def recompute(r_json):
    pari.allocatemem(10**8, STACK * 2**30, silent=True)
    r = json.loads(r_json)
    r = {k: v for k, v in r.items() if k not in ("status", "error", "time")}
    F = NumberField(sum(ZZ(c) * x**i for i, c in enumerate(r["coeffs"])), 'phi')
    P, Nm, Np = [ideal_from_data(F, r[k]) for k in ("P", "Nminus", "Nplus")]
    t = time.time()
    try:
        alarm(TIMEOUT)
        X = BruhatTitsQuotientNF(P, Nm, Np)
        X.compute_quotient(max_genus=G)
        r.update({"status": "computed", "genus": int(X.genus()),
                  "num_vertices": int(X.get_num_verts()),
                  "num_edges": int(len(X.get_edge_list()))})
        chi = X.euler_characteristic()
        chi0 = X.expected_euler_characteristic()
        cancel_alarm()
        r["euler_check"] = bool(chi == chi0)
        r["euler_characteristic"] = str(chi)
    except GenusBoundExceeded:
        cancel_alarm()
        r["status"] = "genus_exceeds_bound"
    except AlarmInterrupt:
        r["status"] = "timeout"
    except Exception as e:
        cancel_alarm()
        r.update({"status": "error", "error": repr(e)[:300]})
    r["time"] = round(time.time() - t, 2)
    return json.dumps(r, default=_to_json)


bad = [r for f in sorted(glob.glob(os.path.join(res_dir, "*.jsonl")))
       for r in map(json.loads, open(f)) if r["status"] in ("error", "timeout")]
print("recomputing %s candidates" % len(bad), flush=True)
out = []
for _, res in recompute([json.dumps(r) for r in bad]):
    r = json.loads(res)
    print(r["label"], r["P"]["norm"], r["Nminus"]["norm"], r["Nplus"]["norm"],
          r["status"], r.get("genus"), r.get("error"), r["time"], flush=True)
    out.append(res)
with open(rerun_file, "w") as fh:
    fh.write("\n".join(out) + "\n")
print("done", flush=True)
