r"""
Download from the LMFDB the totally real fields used in the tabulation.

Usage:  python3 fetch_fields.py [OUT]        (default OUT = data/fields.json)

A Shimura curve X_{p N^-, N^+} of genus g over a totally real field F of degree
n satisfies C_F Phi(p N^-) Psi(N^+) < g + 1, with
C_F = (3/16) d_F^{3/2} zeta_F(2) / (2 pi)^{2n}. The number of primes dividing
D = p N^- has the parity of n + 1, so zeta_F(2) Phi(D) is at least 4/3 for n
even (one prime, of norm 2 at best) and at least 16/9 for n odd (two primes).
For g = 3 this gives

    d_F^{3/2} < 16 (2 pi)^{2n}   (n even),     d_F^{3/2} < 12 (2 pi)^{2n}   (n odd).

For n = 10 the bound gives d_F^{1/n} < 13.95, and there are no totally real
fields of degree 10 with root discriminant at most 14 (Voight); for n >= 11
it contradicts the Odlyzko bounds. So only n <= 9 is needed, and the LMFDB
is complete for totally real fields in these ranges.

The output is a dictionary {degree: [{"label", "coeffs", "disc_abs"}, ...]},
the input expected by tabulate.sage and compare_voight.sage.
"""
import json
import math
import sys
import time
import urllib.parse
import urllib.request

API = "https://www.lmfdb.org/api/nf_fields/"
G = 3


def disc_bound(n, g=G):
    r"""
    Return the bound for d_F, for fields of degree ``n`` with a curve of genus <= g.
    """
    m = 4 / 3 if n % 2 == 0 else 16 / 9          # lower bound for zeta_F(2) Phi(D)
    return ((g + 1) * 16 / 3 / m * (2 * math.pi) ** (2 * n)) ** (2 / 3)


def get_json(url, tries=6):
    r"""
    Return the JSON answer of the LMFDB API to ``url``, retrying with a
    growing delay when the server answers with something else (for instance
    when it limits the rate of requests).
    """
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as f:
                return json.load(f)
        except (ValueError, OSError):
            if k == tries - 1:
                raise
            time.sleep(10 * 2 ** k)


def fetch(n, bound):
    out = []
    offset = 0
    while True:
        params = {
            "degree": "i%d" % n,
            "r2": "i0",
            "disc_abs": 'py{"$lte":%d}' % math.floor(bound),
            "_fields": "label,coeffs,disc_abs",
            "_format": "json",
            "_offset": str(offset),
        }
        url = API + "?" + urllib.parse.urlencode(params)
        page = get_json(url)
        data = page["data"]
        out += [{"label": r["label"], "coeffs": r["coeffs"],
                 "disc_abs": r["disc_abs"]} for r in data]
        if not data or "next" not in page:
            break
        offset += len(data)
        time.sleep(2)
    out.sort(key=lambda r: (r["disc_abs"], r["label"]))
    return out


if __name__ == "__main__":
    outfile = sys.argv[1] if len(sys.argv) > 1 else "data/fields.json"
    fields = {"1": [{"label": "1.1.1.1", "coeffs": [0, 1], "disc_abs": 1}]}
    for n in range(2, 10):
        b = disc_bound(n)
        fields[str(n)] = fetch(n, b)
        print("degree %d: d_F < %.4g, %d fields" % (n, b, len(fields[str(n)])))
    with open(outfile, "w") as f:
        json.dump(fields, f, indent=0)
        f.write("\n")
