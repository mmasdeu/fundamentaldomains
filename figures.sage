# Draw the figures of Section 4 of the article as TikZ pictures.
#
# Usage:  sage figures.sage [OUTDIR]       (default OUTDIR: figures)
#
# Writes, for each example, OUTDIR/<name>_domain.tex (the fundamental domain
# with its boundary) and OUTDIR/<name>_quotient.tex (the quotient graph), to be
# included with \input in a document that loads TikZ and defines the colour
# fdred (the red of the website: \definecolor{fdred}{HTML}{E4002B}).
#
# Style (as on the website): white and black vertices are the two parities of
# the tree, which Gamma preserves. Vertices are labelled by the word of their
# geodesic from the standard vertex (BruhatTitsTreeNF.vertex_label). In the
# quotient graph a number inside a vertex, or in red on an edge, is the order
# of its stabilizer in Gamma/{+-1}; unlabelled ones have stabilizer {+-1}.
# Parallel edges are drawn as parallel segments.
# The layout of the quotient graphs is the Kamada-Kawai layout of networkx,
# which is deterministic.

import os
import sys
from collections import defaultdict
import networkx as nx
sys.path.insert(0, '.')
from btquotients_nf import BruhatTitsQuotientNF

OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUTDIR, exist_ok=True)

STYLE = r"""[x=1cm, y=1cm, every node/.style={font=\scriptsize},
  v/.style={circle, draw, line width=0.6pt, inner sep=0pt, minimum size=%s},
  even/.style={v, fill=white}, odd/.style={v, fill=black, text=white},
  e/.style={line width=0.5pt}, s/.style={text=fdred, font=\tiny\bfseries}]"""


def parity(BT, M):
    return int(BT.distance_to_origin(M)) % 2


def domain_tikz(X, dx=1.05, dy=0.42):
    r"""
    The fundamental domain of ``X`` and the vertices adjacent to it, drawn as a
    tree growing to the right from the standard vertex. Each boundary vertex
    is followed by the label of the vertex of the fundamental domain to which
    it is equivalent.
    """
    BT = X.get_tree()
    S = X.get_fundom_graph()
    V = set(v.rep for v in X.get_vertex_list())
    root = BT.vertex(1)
    label = lambda M: BT.vertex_label(M, latex=True)
    children = defaultdict(list)
    depth = {root: 0}
    order = [root]
    for M in order:
        for N in S.neighbor_iterator(M):
            if N not in depth:
                depth[N] = depth[M] + 1
                children[M].append(N)
                order.append(N)
    for M in children:
        children[M].sort(key=lambda N: BT.vertex_path(N))
    y = {}
    row = [0]

    def place(M):
        if not children[M]:
            y[M] = -row[0] * dy
            row[0] += 1
        else:
            for N in children[M]:
                place(N)
            y[M] = (y[children[M][0]] + y[children[M][-1]]) / 2
    place(root)
    name = {M: "n%d" % i for i, M in enumerate(order)}
    out = [r"\begin{tikzpicture}" + STYLE % "5pt"]
    for M in order:
        x = depth[M] * dx
        st = "odd" if parity(BT, M) else "even"
        if M in V:
            out.append(r"\node[%s, label={[inner sep=1pt]above left:$%s$}] (%s) at (%.3f,%.3f) {};"
                       % (st, label(M), name[M], x, y[M]))
        else:
            w = label(S.get_vertex(M).rep)
            out.append(r"\node[%s, scale=0.8, label={[inner sep=2pt]right:$%s$\;{\color{fdred}$\sim %s$}}] (%s) at (%.3f,%.3f) {};"
                       % (st, label(M), w, name[M], x, y[M]))
    for M in order:
        for N in children[M]:
            out.append(r"\draw[e] (%s) -- (%s);" % (name[M], name[N]))
    out.append(r"\end{tikzpicture}")
    return "\n".join(out) + "\n"


def quotient_tikz(X, width=5.0, labels=True, gap=0.07, node_size="9pt"):
    r"""
    The quotient graph of ``X``; parallel edges are drawn as parallel segments,
    and the stabilizer orders of a bundle of parallel edges are written once.
    """
    BT = X.get_tree()
    Vl = X.get_vertex_list()
    El = X.get_edge_list()
    vstab = [len(s) // 2 for s in X.get_vertex_stabs()]
    estab = [len(s) // 2 for s in X.get_edge_stabilizers()]
    G = nx.Graph()
    G.add_nodes_from(range(len(Vl)))
    G.add_edges_from((e.origin.label, e.target.label) for e in El
                     if e.origin.label != e.target.label)
    pos = nx.kamada_kawai_layout(G)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    sc = width / max(max(xs) - min(xs), max(ys) - min(ys))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    P = {i: ((pos[i][0] - cx) * sc, (pos[i][1] - cy) * sc) for i in pos}
    out = [r"\begin{tikzpicture}" + STYLE % node_size]
    # edges first, so that the vertices are drawn on top of their ends;
    # parallel edges are drawn as parallel segments
    groups = defaultdict(list)
    for j, e in enumerate(El):
        a, b = e.origin.label, e.target.label
        groups[(min(a, b), max(a, b))].append(j)
    for (a, b), js in sorted(groups.items()):
        m = len(js)
        st = sorted(set(estab[j] for j in js if estab[j] > 1))
        lab = (r" node[s, fill=white, inner sep=0.6pt] {%s}" % ",".join(map(str, st))) if st else ""
        if a == b:
            for k in range(m):
                out.append(r"\draw[e] (%.3f,%.3f) to[out=%d, in=%d, looseness=10] (%.3f,%.3f);"
                           % (P[a] + (60 + 40 * k, 120 + 40 * k) + P[a]))
            continue
        (x1, y1), (x2, y2) = P[a], P[b]
        L = sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        nx_, ny_ = -(y2 - y1) / L, (x2 - x1) / L
        for k in range(m):
            o = (k - (m - 1) / 2) * gap
            out.append(r"\draw[e] (%.3f,%.3f) -- (%.3f,%.3f);"
                       % (x1 + o * nx_, y1 + o * ny_, x2 + o * nx_, y2 + o * ny_))
        if lab:
            out.append(r"\path (%.3f,%.3f) --%s (%.3f,%.3f);" % (x1, y1, lab, x2, y2))
    for v in Vl:
        i = v.label
        st = "odd" if parity(BT, v.rep) else "even"
        inside = str(vstab[i]) if vstab[i] > 1 else ""
        lab = ""
        if labels:
            ang = float(atan2(P[i][1], P[i][0]) * 180 / pi) if P[i] != (0, 0) else 90
            lab = r", label={[inner sep=1pt]%.0f:$%s$}" % (ang, BT.vertex_label(v.rep, latex=True))
        out.append(r"\node[%s%s] (v%d) at (%.3f,%.3f) {%s};" % (st, lab, i, P[i][0], P[i][1], inside))
    out.append(r"\end{tikzpicture}")
    return "\n".join(out) + "\n"


def write(name, text):
    with open(os.path.join(OUTDIR, name), "w") as fh:
        fh.write(text)
    print("wrote", os.path.join(OUTDIR, name))


# Section 4.2: F = Q(sqrt(97)), p = (10 - sqrt(97)), N^- = N^+ = (1)
F.<r> = QuadraticField(97)
X = BruhatTitsQuotientNF(F.ideal(10 - r), 1, 1)
X.compute_quotient()
assert (X.genus(), X.get_num_verts(), X.get_num_edges()) == (5, 8, 12)
write("q97_domain.tex", domain_tikz(X))
write("q97_quotient.tex", quotient_tikz(X, width=4.2))

# Section 4.3: F = Q(sqrt(5)), N(p) = 11, N^- = (21)
F.<r> = QuadraticField(5)
X = BruhatTitsQuotientNF(F.ideal(3/2*r - 1/2), 21)
X.compute_quotient()
assert (X.genus(), X.get_num_verts(), X.get_num_edges()) == (65, 16, 80)
write("q5_genus65_quotient.tex", quotient_tikz(X, width=9.0, gap=0.06, node_size="10pt"))
