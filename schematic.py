"""Relation-preserving schematization for the new templates (S, M, L).

A sketcher straightens streets and simplifies outlines. The old template S
was built so that straightening and bounding boxes never changed a QA
relation; on irregular base maps (curved roads, rotated parks, a river)
that no longer holds, so every simplification is checked:

  streets   each chain between two kept points (junctions, street ends,
            building contacts) becomes the straight chord if that keeps
            the chain's relations, else a Douglas-Peucker simplification
            at the largest tolerance that does, else stays as it is;
  polygons  bounding box, else minimum rotated rectangle, else a
            simplified outline, else unchanged -- only shapes with the same
            bounding box as the base polygon (GMDA reads the box) (buildings touching a
            street always stay unchanged; water is only simplified).

"Keeps the relations" means, against the other features:
  * street - polygon: same DE9IM relation (touch / cross / in / disjoint)
    and on the same side of the route-landmark buffer (Linear Ordering and
    Left/Right select by distance);
  * street - street: meets the other streets only where it did before;
  * polygon - polygon: same RCC8 relation.
OPRA is unaffected: it uses the chord of each street piece, and the chain
end points are kept.
"""
import contextlib
import io
import os
import sys

from shapely.geometry import LineString, Point, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import MICROSERVICES                                             # noqa: E402
sys.path.insert(0, os.path.join(MICROSERVICES, "accuracy"))
import make_discriminator_sketchmaps as g                                   # noqa: E402
from qualifier.qualify_DE9IM_linepolygon import topological_relation_line_polygon as de9im  # noqa: E402
from qualifier.utils_i4l import left_or_right                             # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    from qualifier import qualify_RCC8                                    # noqa: E402

BUFFER = 40.0
# Streets are drawn 16 units wide. A building or park that does not touch a
# street must stay clear of its drawn band (half a road plus a margin), or a
# reader -- or someone annotating the sketch -- sees it as touching.
CLEAR = 10.0


def clear_ok(d_orig, d_new):
    """A polygon - street gap after simplification: touching stays touching
    (checked by DE9IM elsewhere); a gap may not shrink below CLEAR, or below
    what the base map already had if that was less."""
    return d_orig <= 1e-9 or d_new >= min(CLEAR, d_orig) - 1e-9


def _route_view(line, poly):
    """What Left/Right and Linear Ordering see of a polygon from a route
    chain: its side, and whether its projection reaches the chain's start
    or end (Allen relation of the landmark with the segment)."""
    L = line.length
    ps = [line.project(Point(q)) for q in poly.exterior.coords]
    return left_or_right(line, poly.exterior), min(ps) <= 1e-6, max(ps) >= L - 1e-6


def rcc(a, b):
    with contextlib.redirect_stdout(io.StringIO()):
        return qualify_RCC8.polygonal_topology(a, b)


def _rect(ring):
    xs, ys = zip(*ring)
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _ring(poly):
    return [tuple(map(float, p)) for p in list(poly.exterior.coords)[:-1]]


def schematize_safe(cell, route_keys=()):
    """route_keys: street keys carrying route pieces; their chains must also
    keep every nearby landmark's side and projection."""
    route_keys = set(route_keys)
    """cell: unsplit streets + landmarks / parks / water rings."""
    layers = {"landmarks": cell["landmarks"], "parks": cell["parks"], "water": cell.get("water", {})}
    rings = {(lay, k): r for lay, d in layers.items() for k, r in d.items()}
    P0 = {key: Polygon(r) for key, r in rings.items()}
    streets = g.add_contact_vertices(cell["streets"], list(rings.values()))
    ends = {tuple(c[0]) for c in streets.values()} | {tuple(c[-1]) for c in streets.values()}
    poly_pts = {tuple(p) for r in rings.values() for p in r}
    L0 = {k: LineString(c) for k, c in streets.items()}

    def street_ok(k, orig, cand):
        if not cand.is_valid or cand.length == 0:
            return False
        a, b = cand.coords[0], cand.coords[-1]
        for key, P in P0.items():
            if orig.distance(P) > BUFFER + 5 and cand.distance(P) > BUFFER + 5:
                continue
            if (orig.distance(P) <= BUFFER) != (cand.distance(P) <= BUFFER):
                return False
            if de9im(orig, P) != de9im(cand, P):
                return False
            if not clear_ok(orig.distance(P), cand.distance(P)):
                return False
            if k in route_keys and key[0] == "landmarks" and orig.distance(P) <= 2 * BUFFER                     and _route_view(orig, P) != _route_view(cand, P):
                return False
        for o, Lo in L0.items():
            if o == k or not cand.envelope.intersects(Lo.envelope):
                continue
            x = cand.intersection(Lo)
            if x.is_empty:
                continue
            pts = [p for gm in getattr(x, "geoms", [x]) for p in gm.coords]
            if any(min(abs(p[0] - q[0]) + abs(p[1] - q[1]) for q in (a, b)) > 1e-6 for p in pts):
                return False
        return True

    kept = {}
    for k, coords in streets.items():
        idx = [0] + [i for i, p in enumerate(coords[1:-1], 1)
                     if tuple(p) in ends or tuple(p) in poly_pts] + [len(coords) - 1]
        new = [coords[0]]
        for i, j in zip(idx[:-1], idx[1:]):
            chain = coords[i:j + 1]
            orig = LineString(chain)
            choice = chain
            for tol in (None, 12.0, 6.0, 3.0, 1.5):
                cand = [chain[0], chain[-1]] if tol is None else list(orig.simplify(tol).coords)
                if len(cand) >= len(chain):
                    continue
                if street_ok(k, orig, LineString(cand)):
                    choice = cand
                    break
            new.extend(tuple(map(float, p)) for p in choice[1:])
        kept[k] = new
    L1 = {k: LineString(c) for k, c in kept.items()}

    contacts = {tuple(p) for c in kept.values() for p in c} & poly_pts

    def poly_ok(key, cand, done):
        if not cand.is_valid:
            return False
        orig = P0[key]
        for k, Ln in L1.items():
            Lo = L0[k]
            if Lo.distance(orig) > BUFFER + 5 and Ln.distance(cand) > BUFFER + 5:
                continue
            if (Lo.distance(orig) <= BUFFER) != (Ln.distance(cand) <= BUFFER):
                return False
            if de9im(Lo, orig) != de9im(Ln, cand):
                return False
            if not clear_ok(Lo.distance(orig), Ln.distance(cand)):
                return False
        for other, Po in P0.items():
            if other == key:
                continue
            Pn = done.get(other, Po)
            if not cand.envelope.buffer(2).intersects(Pn.envelope) and not orig.envelope.buffer(2).intersects(Po.envelope):
                continue
            if rcc(orig, Po) != rcc(cand, Pn):
                return False
        return True

    done = {}
    for key, r in rings.items():
        lay = key[0]
        if lay != "water" and any(tuple(p) in contacts for p in r):
            continue
        poly = P0[key]
        cands = []
        if lay != "water":
            cands += [Polygon(_rect(r)), poly.minimum_rotated_rectangle]
        cands += [poly.simplify(5.0), poly.simplify(3.0)]
        for c in cands:
            # GMDA reads each polygon's bounding box: a simplification must
            # keep it, so the error-free sketch is GMDA-perfect
            same_box = all(abs(u - v) < 1e-9 for u, v in zip(c.bounds, poly.bounds))
            if c.geom_type == "Polygon" and same_box and poly_ok(key, c, done):
                done[key] = c
                break

    # Route pieces (what Left/Right and Linear Ordering relate): every
    # landmark near a piece must keep its side and projection; where it does
    # not, the landmark and that street go back to their base geometry.
    import make_sketch_set as ms
    for _ in range(10):
        p0 = ms.split_at_junctions(g.add_contact_vertices(streets, list(rings.values())))
        new_rings = {key: (_ring(done[key]) if key in done else r) for key, r in rings.items()}
        p1 = ms.split_at_junctions(g.add_contact_vertices(kept, list(new_rings.values())))
        bad = set()
        for pk in p0:
            if pk.split("#", 1)[0] not in route_keys or pk not in p1:
                continue
            A, B = LineString(p0[pk]), LineString(p1[pk])
            for key in rings:
                if key[0] != "landmarks" or A.distance(P0[key]) > 2 * BUFFER:
                    continue
                if _route_view(A, P0[key]) != _route_view(B, Polygon(new_rings[key])):
                    bad.add((pk.split("#", 1)[0], key))
        if not bad:
            break
        for street, key in bad:
            kept[street] = list(streets[street])
            done.pop(key, None)
    out = {"streets": kept}
    for lay, d in layers.items():
        out[lay] = {k: (_ring(done[(lay, k)]) if (lay, k) in done else list(r)) for k, r in d.items()}
    stats = {"streets straightened": sum(1 for k in kept if len(kept[k]) < len(streets[k])),
             "polygons simplified": len(done), "polygons": len(rings)}
    return out, stats
