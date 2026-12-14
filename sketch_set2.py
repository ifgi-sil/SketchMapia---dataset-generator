"""Sketch map set v2 on the base maps S, M, L (sketch_templates.py).

Error instances are generated, not hand-placed: for every error type, every
place on the map where it can apply is tried, and an instance is kept only
if, measured with the accuracy service's own qualifiers against the
control sketch (N0), it changes exactly the QA measures of its type and
nothing GMDA reads (a QA error keeps every bounding box and junction; a
GMDA error keeps every QA relation).

  QA   Q1 LeftRight      route piece detours round a near-route landmark
       Q2 Connectedness  street end cut back 25 from its junction (+ OPRA)
       Q3 RCC            park outline opened round the building inside
       Q4 DE9IM          contact removed / street bent to touch a building
       Q5 OPRA           dead-end street turned about its junction
       Q6 LinearOrdering route piece bulged so a landmark's interval shifts
  GMDA G1 rotate+scale, G2 x-scale, G3 shear (whole map, 2 strengths)
       G4 landmark moved, G5 junction slid along its street, G6 landmark
       rotated / scaled / sheared
  none N0 control, N1-N3 scale / translate, N4 exact copy

Tiers (one generator, every base map):
  T1 isolation    each type alone, one instance
  T2 interaction  two of a kind; pairs of QA, of GMDA, QA x GMDA
  T3 count        2, 4, 8, 16 errors: one QA type alone, or all QA types
                  mixed with GMDA none / level 1 / level 2 (2 replicates);
                  a cell the map has too few instances for is skipped and
                  listed in skipped.csv

    python sketch_set2.py [S M L]     -> scripts/sketch_set2/<map>/
"""
import contextlib
import csv
import io
import json
import math
import os
import random
import sys
import time
from copy import deepcopy

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, HERE)
from paths import MICROSERVICES                                             # noqa: E402
sys.path.insert(0, os.path.join(MICROSERVICES, "accuracy"))
import make_discriminator_sketchmaps as g                                 # noqa: E402
import make_sketch_set as ms                                              # noqa: E402
import sketch_templates as stp                                            # noqa: E402
from base_preview import frame                                            # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    from qualifier.geojsonLoader import load_map_geojson                  # noqa: E402
    from qualifier.qualify_RCC8 import qualify_rcc8                       # noqa: E402
    from qualifier.qualify_DE9IM_linepolygon import qualify_DE9IM_linepolygon  # noqa: E402
    from qualifier.qualify_OPRA import qualify_OPRA                       # noqa: E402
    from qualifier.qualify_street_topology import qualify_street_connectivity  # noqa: E402
    from qualifier.qualify_linearOrdering import qualify_linear_ordering  # noqa: E402
    from qualifier.qualify_LeftRight import qualify_LeftRight             # noqa: E402

OUT = os.path.join(HERE, "sketch_set2")

# the gmda service's own functions (its views import only Django's request
# helpers, which load without settings)
import importlib.util                                                      # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "gmda_views", os.path.join(MICROSERVICES, "gmda", "microservice", "views.py"))
gmda_views = importlib.util.module_from_spec(_spec)
with contextlib.redirect_stdout(io.StringIO()):
    _spec.loader.exec_module(gmda_views)
ASPECTS = ["CanOrg", "CanAcc", "ScaBias", "DistAcc", "RotBias", "AngAcc"]
# When does GMDA "change"? GMDA's measures are continuous (Gardony et al.
# 2016 define no threshold); values are reported to 4 decimals.
#  landmark: any change in a reported value (RotBias: beyond its rounding
#            wobble of up to 0.0002 deg under a pure scale/shift);
#  junction: 0.001, because a pure scale of the map already changes junction
#            GMDA by up to 0.0005 (each junction is a fixed 1-unit box that
#            does not scale with the map).
GMDA_TOL = {"landmark": {"default": 0.00005, "RotBias": 0.0005},
            "junction": {"default": 0.001, "RotBias": 0.1}}
QA_TYPES = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
# heavy tier only (see heavy_design): SN two street names swapped, ML a
# building drawn in the wrong place (other side of the route, or two
# buildings in each other's places), SR the same name swap with a route
# street (the route stays on the drawn line, only the names trade places)
HEAVY_ONLY = ["SN", "SR", "ML"]
QA_OF = {"Q1": {"LeftRight"}, "Q2": {"Connectedness", "OPRA"}, "Q3": {"RCC"},
         "SN": {"Connectedness", "OPRA"},
         "SR": {"Connectedness", "OPRA", "LeftRight", "LinearOrdering"}, "ML": {"LeftRight", "LinearOrdering"},
         "Q4": {"DE9IM"}, "Q5": {"OPRA"}, "Q6": {"LinearOrdering"}}
LANDMARK_GMDA = {"G1", "G2", "G3", "G4", "G6", "ML"}
JUNCTION_GMDA = {"G1", "G2", "G3", "G5", "SN", "SR"}
GLOBAL = {"G1", "G2", "G3", "N1", "N2", "N3"}
POOL_MAX = 24
COUNTS = [2, 4, 8, 16]
POLY_LAYERS = ("landmarks", "parks", "water")


# ---------------------------------------------------------------------------
# building a sketch from the schematized base + instances
# ---------------------------------------------------------------------------
def _runs(tpl, inst):
    """A street override reduced to the run of vertices it changes, with one
    unchanged anchor vertex on each side: (street, old run, new run, base
    indices). Overrides of the same street then compose when their runs do
    not overlap (e.g. two detours on different pieces of one street)."""
    if "_runs" in inst:
        return inst["_runs"]
    base = tpl["schematic"]["streets"]
    out = []
    for k, new in inst["over"].get("streets", {}).items():
        old = [tuple(q) for q in base[k]]
        new = [tuple(q) for q in new]
        nb, nn = len(old), len(new)
        i = 0
        while i < min(nb, nn) and old[i] == new[i]:
            i += 1
        j = 0
        while j < min(nb, nn) - i and old[nb - 1 - j] == new[nn - 1 - j]:
            j += 1
        a, b = max(i - 1, 0), min(nb - j, nb - 1)
        out.append((k, old[a:b + 1], new[a:nn - (nb - 1 - b)], set(range(a, b + 1))))
    inst["_runs"] = out
    return out


def _apply_run(coords, old, new):
    cs = [tuple(q) for q in coords]
    n = len(old)
    for i in range(len(cs) - n + 1):
        if cs[i:i + n] == old:
            return cs[:i] + list(new) + cs[i + n:]
    raise ValueError("edit no longer applies (overlapping edits)")


def build2(tpl, instances=(), globs=(), exact=False):
    """instances: dicts with 'over' {layer: {key: coords}}, relative to the
    schematized base; street overrides are applied as runs (see _runs), so
    several instances can edit one street. globs: [(code, strength)]."""
    if exact:
        cell = ms._cell(tpl)
    else:
        cell = deepcopy(tpl["schematic"])
    for inst in instances:
        for layer, d in inst["over"].items():
            if layer == "streets":
                for k, old, new, _ in _runs(tpl, inst):
                    cell["streets"][k] = _apply_run(cell["streets"][k], old, new)
            else:
                cell[layer].update(deepcopy(d))
        for pk, hole in inst.get("cut", {}).items():
            cut = Polygon(cell["parks"][pk]).difference(Polygon(hole))
            if cut.geom_type != "Polygon":
                raise ValueError("park cut falls apart")
            cell["parks"][pk] = [tuple(map(float, q)) for q in list(cut.exterior.coords)[:-1]]
    cell["streets"] = ms.split_at_junctions(g.add_contact_vertices(cell["streets"], ms._polys(cell)))
    # swapped street names: the drawing stays, the two streets' names (and
    # so what they are aligned to) trade places, piece by piece
    swaps = [p for inst in instances for p in inst.get("swap", ())]
    if swaps:
        st = dict(cell["streets"])
        for a, b in swaps:
            st[a], st[b] = cell["streets"][b], cell["streets"][a]
        cell["streets"] = st
        cell["_swaps"] = swaps
    for code, strength in globs:
        fn = ms.global_fn(code, strength)
        cell = {**{lay: {k: fn(v) for k, v in cell[lay].items()} for lay in ("streets",) + POLY_LAYERS},
                **({"_swaps": cell["_swaps"]} if "_swaps" in cell else {})}
    return cell


def _unswapped(cell):
    """The drawing as drawn: a name swap undone (drawing rules are about
    geometry, and the per-street references are the base's)."""
    if not cell.get("_swaps"):
        return cell
    st = dict(cell["streets"])
    for a, b in reversed(cell["_swaps"]):
        st[a], st[b] = st[b], st[a]
    return {**cell, "streets": st}


# ---------------------------------------------------------------------------
# QA with the accuracy service's qualifiers
# ---------------------------------------------------------------------------
def _data(tpl, cell):
    seq = tpl["_seq"]
    feats = []
    drawn = ms.drawn_as(cell)
    for k, coords, kind in ms._items(cell):
        route = kind == "street" and ms.is_route(tpl, drawn.get(k, k))
        props = {"id": k, "isRoute": "Yes" if route else None,
                 "SketchRouteSeqOrder": seq.get(drawn.get(k, k)) if route else None,
                 "feat_type": {"park": "park", "water": "water", "landmark": "Landmark"}.get(kind),
                 "otype": "Line" if kind == "street" else "Polygon"}
        feats.append(g._feature(props, coords, kind == "street"))
    with contextlib.redirect_stdout(io.StringIO()):
        return load_map_geojson({"type": "FeatureCollection", "features": feats}, "sketch_map")[1]


def _rels(fn, data):
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(data)
    return {(str(r["obj 1"]), str(r["obj 2"])): r["relation"] for r in out[3]}


def relations(tpl, cell):
    data = _data(tpl, cell)
    return data, {"RCC": _rels(qualify_rcc8, data), "DE9IM": _rels(qualify_DE9IM_linepolygon, data),
                  "OPRA": _rels(qualify_OPRA, data),
                  "Connectedness": _rels(qualify_street_connectivity, data)}


NULL = {"RCC": "dc", "DE9IM": "disjoint", "Connectedness": "disconnected"}


def _route_rels(data_c, data_s):
    with contextlib.redirect_stdout(io.StringIO()):
        lo_c, lr_c = qualify_linear_ordering(data_c), qualify_LeftRight(data_c)
        ctx = {"base_route_landmarks": lo_c[2]["route_landmarks"], "base_lr_pairs": lr_c[2]["pairs"],
               "base_route_length": lo_c[2]["route_length"], "base_landmark_ids": lo_c[2]["landmark_ids"]}
        lo_s, lr_s = qualify_linear_ordering(data_s, ctx), qualify_LeftRight(data_s, ctx)
        uctx = {"route_landmarks_fixed": lo_s[2]["route_landmarks"], "lr_pairs_fixed": lr_s[2]["pairs"]}
        lo_c, lr_c = qualify_linear_ordering(data_c, uctx), qualify_LeftRight(data_c, uctx)
    d = lambda q: {(str(r["obj 1"]), str(r["obj 2"])): r["relation"] for r in q[3]}
    return d(lo_c), d(lo_s), d(lr_c), d(lr_s)


def changed(tpl, cell):
    """QA measures on which `cell` differs from the control (N0)."""
    data_c, rc = tpl["_ctrl_rel"]
    try:
        data_s, rs = relations(tpl, cell)
    except Exception:
        return None
    out = set()
    for m, null in NULL.items():
        a, b = rc[m], rs[m]
        if any(a.get(k, null) != b.get(k, null) for k in set(a) | set(b)):
            out.add(m)
    if rc["OPRA"] != rs["OPRA"]:
        out.add("OPRA")
    try:
        lo_c, lo_s, lr_c, lr_s = _route_rels(data_c, data_s)
    except Exception:
        return None
    if lo_c != lo_s:
        out.add("LinearOrdering")
    if lr_c != lr_s:
        out.add("LeftRight")
    return out


def _fc(tpl, cell, sketch):
    feats = []
    for k, coords, kind in ms._items(cell):
        props = {"id": k, "otype": "Line" if kind == "street" else "Polygon"}
        if sketch:
            props["sid"] = k
        else:
            props["SketchAlign"] = [k]          # one-to-one alignment, as after the app's alignment step
        feats.append(g._feature(props, coords, kind == "street"))
    return {"type": "FeatureCollection", "features": feats}


def gmda(tpl, cell):
    base, sk = tpl["_base_fc"], _fc(tpl, cell, True)
    with contextlib.redirect_stdout(io.StringIO()):
        land = gmda_views.compute_gmda(base, sk)
        junc = gmda_views.compute_JunctionGMDA(base, sk)
    return land, junc


def gm_changed(tpl, cell):
    """(landmark GMDA changes?, junction GMDA changes?) against N0."""
    out = []
    for part, got, ref in zip(("landmark", "junction"), gmda(tpl, cell), tpl["_ctrl_gm"]):
        tol = GMDA_TOL[part]
        out.append(any(got.get(a) is None or ref.get(a) is None
                       or abs(got[a] - ref[a]) > tol.get(a, tol["default"]) for a in ASPECTS))
    return tuple(out)


def gm_expected(codes):
    return bool(set(codes) & LANDMARK_GMDA), bool(set(codes) & JUNCTION_GMDA)


def _bboxes(cell):
    return {(lay, k): tuple(round(v, 6) for v in Polygon(r).bounds)
            for lay in POLY_LAYERS for k, r in cell[lay].items()}


def _junctions(cell):
    cnt = {}
    for c in cell["streets"].values():
        for p in (tuple(c[0]), tuple(c[-1])):
            cnt[p] = cnt.get(p, 0) + 1
    return {p for p, n in cnt.items() if n >= 2}


CLEAR = 10.0          # schematic.CLEAR: half a drawn road (8) plus a margin
CLEAR_SLACK = 1.5     # whole-map squash / shear may shave a little off a gap
# A street end that does not touch another street must stop this far from it
# (centre lines): with roads drawn 16 wide and round ends the gap is visible,
# and it is far outside the app's validation, which snaps street ends within
# 6 units back onto the nearest street (sketch_templates.SNAP is the same 26).
DEAD_END_GAP = 26.0


def _end_gaps(cell):
    """{(street key, 0 | -1): distance from that end to the nearest other street}."""
    from shapely.geometry import LineString as _LS, Point as _Pt
    lines = {k: _LS(c) for k, c in cell["streets"].items()}
    out = {}
    for k, c in cell["streets"].items():
        own = math.dist(c[0], c[-1])                     # a loop nearly closing on itself
        for idx in (0, -1):
            p = _Pt(c[idx])
            d = min((L.distance(p) for j, L in lines.items() if j != k), default=1e9)
            out[(k, idx)] = min(d, own) if own > 1e-6 else d
    return out


def _near_misses(cell):
    """{(street key, 0 | -1): distance from that end to the nearest street
    that does not reach it} - a junction or a dead end that another street
    passes by without touching."""
    from shapely.geometry import LineString as _LS, Point as _Pt
    lines = {k: _LS(c) for k, c in cell["streets"].items()}
    out = {}
    for k, c in cell["streets"].items():
        for idx in (0, -1):
            p = _Pt(c[idx])
            ds = [d for j, L in lines.items() if j != k for d in [L.distance(p)] if d > 1e-6]
            out[(k, idx)] = min(ds, default=1e9)
    return out


def _gaps(cell):
    """{(polygon key, street key): distance} for every polygon - street pair
    closer than 2 * CLEAR."""
    from shapely.geometry import LineString as _LS
    lines = {k: _LS(c) for k, c in cell["streets"].items()}
    out = {}
    for lay in POLY_LAYERS:
        for k, r in cell.get(lay, {}).items():
            P = Polygon(r)
            for s, L in lines.items():
                d = L.distance(P)
                if d < 2 * CLEAR:
                    out[((lay, k), s)] = d
    return out


def drawing_ok(tpl, cell):
    """Sketch drawing rules, for every generated sketch map:
      * a building or park that does not touch a street stays clear of its
        drawn band: at least CLEAR, or what the error-free sketch already had
        (minus a little slack for whole-map distortions); a building an error
        moves off a street must get clear of it, not stay in the band;
      * no point where exactly two street pieces meet (a junction needs more
        than two streets; two pieces meeting end to end are one street);
      * a street end that touches no street stops at least DEAD_END_GAP from
        the others (roads leaving the map at the frame edge excepted)."""
    cell = _unswapped(cell)
    ctrl = tpl.setdefault("_ctrl_gaps", _gaps(tpl["_ctrl"]))
    for pair, d in _gaps(cell).items():
        if d <= 1e-9:
            continue                                   # touching: DE9IM decides
        before = ctrl.get(pair, 2 * CLEAR)
        need = CLEAR if before <= 1e-9 else min(CLEAR, before)
        if d < need - CLEAR_SLACK:
            return False
    # street ends: a dead end stays visibly clear of the other streets (an
    # error that cuts a street end must cut it back far enough)
    ctrl_ends = tpl.setdefault("_ctrl_end_gaps", _end_gaps(tpl["_ctrl"]))
    W_, H_ = stp.bp.W, stp.bp.H
    for end, d in _end_gaps(cell).items():
        if d <= 1e-6:
            continue                                   # joined to a street
        p = cell["streets"][end[0]][end[1]]
        if min(p[0], p[1], W_ - p[0], H_ - p[1]) <= 7.0:
            continue                                   # a road leaving the map
        before = ctrl_ends.get(end, DEAD_END_GAP)
        need = DEAD_END_GAP if before <= 1e-6 else min(DEAD_END_GAP, before)
        if d < need - CLEAR_SLACK:
            return False
    # no street passes a street end (a junction included) without touching
    # it: closer than the app's snap distance it gets snapped, and it reads
    # as a connection either way
    ctrl_near = tpl.setdefault("_ctrl_near_misses", _near_misses(tpl["_ctrl"]))
    for end, d in _near_misses(cell).items():
        before = ctrl_near.get(end, CLEAR)
        if d < min(CLEAR, before) - CLEAR_SLACK:
            return False
    pieces = ms.split_at_junctions(g.add_contact_vertices(cell["streets"], ms._polys(cell)))
    count = {}
    for c in pieces.values():
        for p in (tuple(c[0]), tuple(c[-1])):
            count[p] = count.get(p, 0) + 1
    from shapely.geometry import LineString as _LS, Point as _Pt
    for p, n in count.items():
        if n == 2 and not any(_LS(c).distance(_Pt(p)) < 1e-9 and tuple(c[0]) != p and tuple(c[-1]) != p
                              for c in pieces.values()):
            return False
    return True


def valid(tpl, code, cell):
    """Does a single instance of `code` do exactly what it should?"""
    ctrl = tpl["_ctrl"]
    if set(cell["streets"]) != set(ctrl["streets"]):
        return False                          # piece keys must match the base map
    if not drawing_ok(tpl, cell):
        return False
    if code in QA_OF:
        if _bboxes(cell) != _bboxes(ctrl):
            return False
        j = _junctions(cell)
        if (code == "Q2" and not j <= _junctions(ctrl)) or (code != "Q2" and j != _junctions(ctrl)):
            return False
        return changed(tpl, cell) == QA_OF[code] and gm_changed(tpl, cell) == (False, False)
    return changed(tpl, cell) == set() and gm_changed(tpl, cell) == gm_expected([code])


# ---------------------------------------------------------------------------
# instance generators (on the schematized base, unsplit streets)
# ---------------------------------------------------------------------------
def _ctx(tpl):
    S = tpl["schematic"]
    pieces = ms.split_at_junctions(g.add_contact_vertices(S["streets"], ms._polys(S)))
    ends = {}
    for pk, c in pieces.items():
        for p in (tuple(c[0]), tuple(c[-1])):
            ends.setdefault(p, set()).add(pk.split("#", 1)[0])
    return S, pieces, ends


def _splice(coords, piece, new_piece):
    """Replace the run of `coords` equal to `piece` by `new_piece`."""
    cs = [tuple(p) for p in coords]
    a, b = tuple(piece[0]), tuple(piece[-1])
    for i, p in enumerate(cs):
        if p == a:
            for j in range(i + 1, len(cs)):
                if cs[j] == b and j - i + 1 == len(piece):
                    return cs[:i] + [tuple(q) for q in new_piece] + cs[j + 1:]
    return None


def _inst(code, label, **over):
    return {"code": code, "label": label, "over": over}


def _piece_parts(line, t_from, t_to):
    """Vertices of `line` strictly between distances t_from and t_to."""
    return [p for p in line.coords if t_from < line.project(Point(p)) < t_to]


def gen_Q1(tpl):
    S, pieces, _ = _ctx(tpl)
    for pk in tpl["route"]:
        line = LineString(pieces[pk])
        street = pk.split("#", 1)[0]
        for lk, ring in S["landmarks"].items():
            P = Polygon(ring)
            if line.distance(P) > 38:
                continue
            ts = [line.project(Point(q)) for q in ring]
            for c, margin in ((12.0, 12.0), (8.0, 8.0), (18.0, 16.0), (5.0, 6.0)):
                t0, t1 = max(min(ts) - c, 2.0), min(max(ts) + c, line.length - 2.0)
                if t1 - t0 < 10:
                    continue
                p, d, n = frame(line, (t0 + t1) / 2 / line.length)
                side = 1 if np.dot(np.array(P.centroid.coords[0]) - p, n) > 0 else -1
                depth = max(np.dot(np.array(q) - p, n * side) for q in ring) + margin
                (qa, _, na), (qb, _, nb) = frame(line, t0 / line.length), frame(line, t1 / line.length)
                new_piece = ([tuple(line.coords[0])] + _piece_parts(line, 0, t0)
                             + [tuple(qa), tuple(qa + na * side * depth), tuple(qb + nb * side * depth), tuple(qb)]
                             + _piece_parts(line, t1, line.length) + [tuple(line.coords[-1])])
                new = _splice(S["streets"][street], pieces[pk], [tuple(map(float, q)) for q in new_piece])
                if new:
                    inst = _inst("Q1", f"{pk} round {lk} (clear {c:.0f})", streets={street: new})
                    inst["ref"] = lk
                    yield inst


Q2_STUBS = (45.0, 60.0)     # drawn only this far from the junction the sketcher knows
Q2_CUTS = (32.0,)           # fallback: the street end left off by this much
Q2_KEEP = 30.0              # at least this much of the street stays drawn


def _boundary_streets(tpl):
    """Streets on the outer edge of the street network, or leaving the map:
    leaving one of them short makes the base map look incomplete."""
    from shapely.ops import polygonize, unary_union
    S = tpl["schematic"]["streets"]
    lines = {k: LineString(c) for k, c in S.items()}
    blocks = [p for p in polygonize(unary_union(list(lines.values()))) if p.area > 50]
    outer = unary_union(blocks).boundary.buffer(1.0)
    out = set()
    for k, L in lines.items():
        if L.intersection(outer).length > 0.3 * L.length:
            out.add(k)
        for p in (L.coords[0], L.coords[-1]):
            if min(p[0], p[1], stp.bp.W - p[0], stp.bp.H - p[1]) <= 7.0:
                out.add(k)
    return out


def gen_Q2(tpl):
    """Connection error: an inner, smaller street (lane or minor; not a main
    road, not on the outer edge, not leaving the map) is drawn short of a
    junction it really reaches -- as someone who is not sure it connects
    would draw it: only a short stub from the junction they know, else the
    end left off by 32. The gap stays visible (drawing rules) and the
    junction stays a junction, so it is a QA-only error. Per street end, the
    first option (shortest stub first) that does exactly that is used."""
    from shapely.ops import substring
    S, _, ends = _ctx(tpl)
    cls = tpl.get("street_classes", {})
    edge = _boundary_streets(tpl)
    for k, coords in S["streets"].items():
        root = k.split("|")[0]
        if k in edge or cls.get(k, cls.get(root)) == "main":
            continue
        L = LineString(coords)
        for end in (0, -1):
            P = tuple(coords[end])
            if not (ends.get(P, set()) - {k}):
                continue                                 # not at a junction
            options = [("stub", s) for s in Q2_STUBS if s < L.length - 26] + [("cut", c) for c in Q2_CUTS]
            for kind, v in options:
                cut = L.length - v if kind == "stub" else v
                if L.length - cut < Q2_KEEP:
                    continue
                part = substring(L, cut, L.length) if end == 0 else substring(L, 0, L.length - cut)
                what = f"drawn only {v:.0f} from its other end" if kind == "stub" else f"cut {v:.0f}"
                inst = _inst("Q2", f"{k} {what}, stops short at {'start' if end == 0 else 'end'}",
                             streets={k: [tuple(map(float, q)) for q in part.coords]})
                try:
                    if valid(tpl, "Q2", build2(tpl, [inst])):
                        yield inst
                        break
                except ValueError:
                    continue


def gen_Q3(tpl):
    S = tpl["schematic"]
    for pk, pring in S["parks"].items():
        park = Polygon(pring)
        for lk, ring in S["landmarks"].items():
            B = Polygon(ring)
            if not park.contains(B):
                continue
            c = np.array(B.centroid.coords[0])
            near = park.exterior.interpolate(park.exterior.project(Point(c)))
            u = np.array(near.coords[0]) - c
            u /= max(np.linalg.norm(u), 1e-9)
            v = np.array([-u[1], u[0]])
            half = max(abs(np.dot(np.array(q) - c, v)) for q in ring) + 8.0
            far = np.linalg.norm(np.array(near.coords[0]) - c) + 10.0
            chan = Polygon([tuple(c + v * half), tuple(c + v * half + u * far),
                            tuple(c - v * half + u * far), tuple(c - v * half)])
            hole = chan.union(B.buffer(8.0, join_style=2))
            cut = park.difference(hole)
            if cut.geom_type != "Polygon":
                continue
            # stored as a cut, so two openings in one park compose
            inst = _inst("Q3", f"{pk} opened round {lk}")
            inst["cut"] = {pk: [tuple(map(float, q)) for q in list(hole.exterior.coords)[:-1]]}
            inst["ref"] = lk
            yield inst


Q4_BENDS = (7.0, 11.0, 13.0)


def gen_Q4(tpl):
    S, pieces, _ = _ctx(tpl)
    route_streets = {pk.split("#", 1)[0] for pk in tpl["route"]}
    lm_pts = {tuple(p): k for k, r in S["landmarks"].items() for p in r}
    # (a) a building corner on a street: the street bends away from it
    for k, coords in S["streets"].items():
        for i, p in enumerate(coords[1:-1], 1):
            if tuple(p) in lm_pts:
                a, b = np.array(coords[i - 1]), np.array(coords[i + 1])
                d = (b - a) / np.linalg.norm(b - a)
                n = np.array([-d[1], d[0]])
                cen = np.array(Polygon(S["landmarks"][lm_pts[tuple(p)]]).centroid.coords[0])
                s = -1 if np.dot(cen - np.array(p), n) > 0 else 1
                # the smallest bend that leaves the building clear of the
                # street's drawn band (one candidate per place, as before)
                for off in Q4_BENDS:
                    new = list(coords)
                    new[i] = tuple(map(float, np.array(p) + n * s * off))
                    inst = _inst("Q4", f"{k} off {lm_pts[tuple(p)]}", streets={k: new})
                    try:
                        if drawing_ok(tpl, build2(tpl, [inst])):
                            break
                    except ValueError:
                        pass
                yield inst
    # (b) a street bent to touch a nearby building corner (not the route)
    for k, coords in S["streets"].items():
        if k in route_streets:
            continue
        line = LineString(coords)
        for lk, ring in S["landmarks"].items():
            dist = line.distance(Polygon(ring))
            if not 4 < dist < 26:
                continue
            v = min(ring, key=lambda q: line.distance(Point(q)))
            t = line.project(Point(v))
            if t < 15 or t > line.length - 15:
                continue
            cs = [tuple(c) for c in coords]
            idx = max(i for i, q in enumerate(cs) if line.project(Point(q)) <= t)
            new = cs[:idx + 1] + [tuple(map(float, v))] + cs[idx + 1:]
            yield _inst("Q4", f"{k} bent to {lk}", streets={k: new})


def gen_Q5(tpl):
    S, pieces, ends = _ctx(tpl)
    for pk, c in pieces.items():
        street = pk.split("#", 1)[0]
        for free, joint in ((tuple(c[-1]), tuple(c[0])), (tuple(c[0]), tuple(c[-1]))):
            if ends.get(free) != {street} or not (ends.get(joint, set()) - {street}):
                continue
            if any(LineString(o).distance(Point(free)) < 1e-6 for o2, o in S["streets"].items() if o2 != street):
                continue
            for ang in (40, -40, 60, -60, 25, -25):
                pts = [tuple(map(float, g.rotate_about([q], ang, cx=joint[0], cy=joint[1])[0])) if tuple(q) != joint
                       else tuple(q) for q in c]
                new = _splice(S["streets"][street], c, pts)
                if new:
                    inst = _inst("Q5", f"{pk} turned {ang:+d}", streets={street: new})
                    inst["ref"] = pk
                    yield inst


def gen_Q6(tpl):
    """A landmark near a junction of the route: the neighbouring route piece
    bends toward it just after / before the junction, so some of its outline
    now projects onto that piece -- its interval reaches across the junction
    (Allen relation with both segments changes), its side does not."""
    S, pieces, _ = _ctx(tpl)
    route = tpl["route"]
    for i, pk in enumerate(route):
        line = LineString(pieces[pk])
        for lk, ring in S["landmarks"].items():
            P = Polygon(ring)
            if line.distance(P) > 40:
                continue
            for j, at_start in ((i + 1, True), (i - 1, False)):
                if not 0 <= j < len(route):
                    continue
                nk = route[j]
                nline = LineString(pieces[nk])
                street = nk.split("#", 1)[0]
                L = nline.length
                for t in (10, 18, 28, 40):
                    tt = t if at_start else L - t
                    if not 4 < tt < L - 4:
                        continue
                    q = nline.interpolate(tt)
                    near = P.exterior.interpolate(P.exterior.project(q))
                    v = np.array(near.coords[0]) - np.array(q.coords[0])
                    dist = np.linalg.norm(v)
                    for keep in (8.0, 14.0):
                        if dist <= keep + 2:
                            continue
                        bump = tuple(map(float, np.array(q.coords[0]) + v / dist * (dist - keep)))
                        cs = [tuple(c) for c in pieces[nk]]
                        idx = max(k for k, p in enumerate(cs) if nline.project(Point(p)) <= tt)
                        new = _splice(S["streets"][street], pieces[nk], cs[:idx + 1] + [bump] + cs[idx + 1:])
                        if new:
                            inst = _inst("Q6", f"{nk} bent toward {lk} ({t} from junction)", streets={street: new})
                            inst["ref"] = lk
                            yield inst


def gen_G4(tpl):
    S = tpl["schematic"]
    for lay in ("landmarks", "parks"):
        for k, ring in S[lay].items():
            for dx, dy in ((14, 0), (-14, 0), (0, 14), (0, -14), (10, 10), (-10, -10), (10, -10), (-10, 10)):
                yield _inst("G4", f"{k} moved {dx:+d},{dy:+d}", **{lay: {k: g.translate(ring, dx, dy)}})


def gen_G5(tpl):
    S, _, ends = _ctx(tpl)
    for k, coords in S["streets"].items():
        line = LineString(coords)
        for i, p in enumerate(coords[1:-1], 1):
            stems = ends.get(tuple(p), set()) - {k}
            if not stems:
                continue
            t = line.project(Point(p))
            for dt in (20, -20, 14, -14):
                if not 10 < t + dt < line.length - 10:
                    continue
                q = line.interpolate(t + dt)
                q = (float(q.x), float(q.y))
                cs = [tuple(c) for c in coords if tuple(c) != tuple(p)]
                tq = line.project(Point(q))
                idx = max(j for j, c in enumerate(cs) if line.project(Point(c)) <= tq)
                over = {k: cs[:idx + 1] + [q] + cs[idx + 1:]}
                for s in stems:
                    sc = [tuple(c) for c in S["streets"][s]]
                    over[s] = [q if c == tuple(p) else c for c in sc]
                yield _inst("G5", f"junction {k}/{'+'.join(sorted(stems))} slid {dt:+d}", streets=over)


def gen_G6(tpl, strength):
    S = tpl["schematic"]
    kind, val = strength
    for k, ring in S["landmarks"].items():
        # about a corner (the first vertex), not the centre: GMDA reads the
        # bounding box, which a rectangle turned about its centre keeps centred
        cx, cy = ring[0]
        if kind == "rotate":
            new = g.rotate_about(ring, val, cx=cx, cy=cy)
        elif kind == "scale":
            new = g.scale_about(ring, val, val, cx=cx, cy=cy)
        elif kind == "stretch":                 # longer along x, from the corner
            new = g.scale_about(ring, val, 1.0, cx=cx, cy=cy)
        else:
            new = g.shear_y(ring, val, x0=cx)
        inst = _inst("G6", f"{k} {kind} {val}", landmarks={k: [tuple(map(float, q)) for q in new]})
        yield inst


# ---------------------------------------------------------------------------
# heavy-tier errors (not validated one by one: the heavy answer key is
# measured on the finished map)
# ---------------------------------------------------------------------------
SN_DIST = 250.0         # the two streets are this close (centre to centre)
SN_ANGLE = 25.0         # and this close to parallel
ML_NEAR = 45.0          # a building this close to the route can be misplaced
ML_GAP = 4.0            # a moved building stays clearly apart from the others
ML_EDGE = 8.0           # and inside the frame


def _street_name(tpl, k):
    nm = tpl["street_names"]
    return nm.get(k, nm.get(k.split("|")[0], k))


def gen_SN(tpl):
    """Two nearby, roughly parallel streets labelled with each other's
    names. Each must carry its own name (one street per name, so its label
    moves with it) and have as many pieces as the other. With a route street
    it is SR: the route stays on the drawn line (see ms.drawn_as)."""
    import itertools
    S, ctrl = tpl["schematic"]["streets"], tpl["_ctrl"]["streets"]
    route = {pk.split("#", 1)[0] for pk in tpl["route"]}
    part = lambda k: int(k.split("|")[1]) if "|" in k and k.split("|")[1].isdigit() else 0
    by_name = {}
    for k in S:
        by_name.setdefault(_street_name(tpl, k), []).append(k)
    order = lambda pk: int(pk.split("#")[1]) if "#" in pk else 0
    pieces = {k: sorted((pk for pk in ctrl if pk.split("#", 1)[0] == k), key=order) for k in S}
    # a name's streets in order, its pieces in order, and its overall line
    units = {}
    for nm, ks in by_name.items():
        ks = sorted(ks, key=part)
        if any(not pieces[k] for k in ks):
            continue
        units[nm] = (any(k in route for k in ks), ks, [p for k in ks for p in pieces[k]], [len(pieces[k]) for k in ks],
                     LineString([q for k in ks for q in S[k]]))
        # a route stretch that is one part of a longer street (S's Elm St
        # east of High St) can carry the wrong name on its own
        if len(ks) > 1:
            for k in ks:
                if k in route:
                    units[f"{nm} ({k})"] = (True, [k], list(pieces[k]), [len(pieces[k])], LineString(S[k]))
    for (na, (ra, ka, pa, sa, La)), (nb, (rb, kb, pb, sb, Lb)) in itertools.combinations(sorted(units.items()), 2):
        if na.split(" (")[0] == nb.split(" (")[0]:
            continue                                     # the same street
        va = np.array(La.coords[-1]) - np.array(La.coords[0])
        vb = np.array(Lb.coords[-1]) - np.array(Lb.coords[0])
        same_way = np.dot(va, vb) > 0
        if sa != (sb if same_way else sb[::-1]):
            continue                                     # same streets and pieces, part by part
        if not 0.5 < La.length / Lb.length < 2.0 or La.centroid.distance(Lb.centroid) > SN_DIST:
            continue
        if abs(np.dot(va, vb)) / (np.linalg.norm(va) * np.linalg.norm(vb)) < math.cos(math.radians(SN_ANGLE)):
            continue
        if ra or rb:
            inst = _inst("SR", f"{ka[0]} and {kb[0]} labelled with each other's names (route street)")
        else:
            inst = _inst("SN", f"{ka[0]} and {kb[0]} labelled with each other's names")
        inst["swap"] = list(zip(pa, pb if same_way else pb[::-1]))
        yield inst


def _ml_place_ok(tpl, new, ignore):
    S = tpl["schematic"]
    W, H = stp.bp.W, stp.bp.H
    Q = Polygon(new)
    if not Q.is_valid or min(min(x, y, W - x, H - y) for x, y in new) < ML_EDGE:
        return False
    if any(LineString(c).intersects(Q) and not LineString(c).touches(Q) for c in S["streets"].values()):
        return False                                     # would sit on a street
    for lay in POLY_LAYERS:
        for j, r in S.get(lay, {}).items():
            if j in ignore:
                continue
            O = Polygon(r)
            if not O.contains(Q) and O.distance(Q) < ML_GAP:
                return False                             # overlapping or almost touching
    return True


def _ml_settle(tpl, ring):
    """Nudge a moved building out of any street's drawn band (0 < d < CLEAR)."""
    from shapely.ops import nearest_points
    ring = [tuple(map(float, p)) for p in ring]
    for _ in range(4):
        Q = Polygon(ring)
        for c in tpl["schematic"]["streets"].values():
            L = LineString(c)
            d = L.distance(Q)
            if 1e-9 < d < CLEAR + 0.5:
                p, q = nearest_points(L, Q)
                v = np.array(q.coords[0]) - np.array(p.coords[0])
                v /= np.linalg.norm(v)
                ring = [tuple(map(float, np.array(x) + v * (CLEAR + 1.0 - d))) for x in ring]
                break
        else:
            return ring
    return None


def gen_ML(tpl):
    """A building near the route drawn in the wrong place: mirrored to the
    other side of the route street it faces, or two buildings drawn in each
    other's places."""
    import itertools
    S = tpl["schematic"]
    route = {pk.split("#", 1)[0] for pk in tpl["route"]}
    lines = {k: LineString(c) for k, c in S["streets"].items() if k in route}
    near = {k: r for k, r in S["landmarks"].items()
            if min(L.distance(Polygon(r)) for L in lines.values()) <= ML_NEAR}
    for k, ring in near.items():                         # other side of the street
        P = Polygon(ring)
        rk, L = min(lines.items(), key=lambda kv: kv[1].distance(P))
        cs = list(L.coords)
        a, b = min(((cs[i], cs[i + 1]) for i in range(len(cs) - 1)),
                   key=lambda s_: LineString(s_).distance(P.centroid))
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        new = [tuple(map(float, a + 2 * np.dot(np.array(p) - a, d) * d - (np.array(p) - a))) for p in ring][::-1]
        if _ml_place_ok(tpl, new, {k}):
            inst = _inst("ML", f"{k} drawn on the other side of {rk}", landmarks={k: new})
            inst["ref"] = k
            yield inst
    for a_, b_ in itertools.combinations(sorted(near), 2):  # in each other's places
        A, B = Polygon(near[a_]), Polygon(near[b_])
        if A.centroid.distance(B.centroid) > 250:
            continue
        sh = np.array(B.centroid.coords[0]) - np.array(A.centroid.coords[0])
        na = _ml_settle(tpl, [tuple(np.array(p) + sh) for p in near[a_]])
        nb = _ml_settle(tpl, [tuple(np.array(p) - sh) for p in near[b_]])
        if na is None or nb is None or Polygon(na).distance(Polygon(nb)) < ML_GAP:
            continue
        if _ml_place_ok(tpl, na, {a_, b_}) and _ml_place_ok(tpl, nb, {a_, b_}):
            inst = _inst("ML", f"{a_} and {b_} drawn in each other's places", landmarks={a_: na, b_: nb})
            inst["ref"] = a_ + "/" + b_
            yield inst


def _touch(inst):
    """Streets and landmarks an instance is about (heavy tier: a name swap
    or a misplaced building never shares a feature with another error)."""
    t = set()
    for lay, d in inst["over"].items():
        t |= {("st" if lay == "streets" else "lm", k.split("#", 1)[0]) for k in d}
    for a, b in inst.get("swap", ()):
        t |= {("st", a.split("#", 1)[0]), ("st", b.split("#", 1)[0])}
    for r in str(inst.get("ref") or "").split("/"):
        if r:
            t |= {("lm", r), ("st", r.split("#", 1)[0])}
    for sep in (" bent to ", " off ", " round ", " toward "):
        if sep in inst["label"]:
            t.add(("lm", inst["label"].split(sep, 1)[1].split(" (")[0]))
    return t


GEN = {"Q1": gen_Q1,"Q2": gen_Q2, "Q3": gen_Q3, "Q4": gen_Q4, "Q5": gen_Q5, "Q6": gen_Q6,
       "G4": gen_G4, "G5": gen_G5}
# tried in this order per landmark; the first that changes only landmark GMDA is kept
G6_STRENGTHS = [("rotate", 25), ("rotate", -25), ("scale", 0.65), ("stretch", 1.4), ("rotate", 15),
                ("rotate", -15), ("scale", 0.8), ("stretch", 1.25), ("rotate", 10), ("rotate", -10)]
GLOBAL_TRY = {"G1": [10, 15, 20, 30, 40], "G2": [0.97, 0.95, 0.92, 0.9, 0.85, 0.8, 0.7],
              "G3": [0.01, 0.02, 0.03, 0.05, 0.07, 0.1], "N1": [None], "N2": [None], "N3": [None]}
# distortion size, to order strengths: level 1 = weakest valid, level 2 = strongest
MAGNITUDE = {"G1": lambda v: v, "G2": lambda v: 1 - v, "G3": lambda v: v}


def pools(tpl, rng, log):
    """Validated instances per type (at most POOL_MAX, one per landmark /
    street, so instances of a type touch different features)."""
    out = {}
    entries = list(GEN.items()) + [("G6", lambda t: (i for st in G6_STRENGTHS for i in gen_G6(t, st)))]
    for code, gen in entries:
        t0 = time.time()
        cands = list(gen(tpl))
        rng.shuffle(cands)
        kept, used, tried = [], set(), 0
        for inst in cands:
            if len(kept) >= POOL_MAX:
                break
            foot = _footprint(inst)
            if foot & used:
                continue
            tried += 1
            try:
                cell = build2(tpl, [inst])
            except ValueError:
                continue
            if valid(tpl, inst["code"], cell):
                kept.append(inst)
                used |= foot
        out[code] = kept
        if code in QA_TYPES:          # unvalidated candidates, for the heavy tier
            out.setdefault("_raw", {})[code] = cands
        log(f"   pool {code:12s} {len(kept):3d} instances  ({tried} tried of {len(cands)}, {time.time() - t0:.0f}s)")
    return out


def _footprint(inst):
    """What an instance occupies: street vertices it changes (with anchors),
    polygons it replaces, and the landmark it is about (one error per
    landmark and type)."""
    tpl = _CURRENT["tpl"]
    foot = {(lay, k) for lay, d in inst["over"].items() if lay != "streets" for k in d}
    for k, _, _, idx in _runs(tpl, inst):
        foot |= {("v", k, i) for i in idx}
    if inst.get("ref"):
        foot.add(("ref", inst["code"], inst["ref"]))
    foot |= {("cut", pk, inst.get("ref")) for pk in inst.get("cut", {})}
    for a, b in inst.get("swap", ()):
        foot |= {("swap", a.split("#", 1)[0]), ("swap", b.split("#", 1)[0])}
    return foot


_CURRENT = {}


def global_levels(tpl, log):
    lv = {}
    for code, tries in GLOBAL_TRY.items():
        ok = [s for s in tries if changed(tpl, build2(tpl, [], [(code, s)])) == set()
              and drawing_ok(tpl, build2(tpl, [], [(code, s)]))]
        if code in MAGNITUDE:
            ok.sort(key=MAGNITUDE[code])
            ok = ok[:1] + ok[-1:] if len(ok) > 1 else ok      # [level 1, level 2]
        lv[code] = ok
        log(f"   global {code}: valid strengths {ok}")
    return lv


# ---------------------------------------------------------------------------
# design table
# ---------------------------------------------------------------------------
def _combine(tpl, insts, globs, expect_qa, rng, pool_by_code, need, tries=6, interacting=False):
    """Pick non-overlapping instances (need: {code: n}) that together change
    exactly expect_qa. Returns the instance list or None.

    interacting=True: no combination was separable, so keep the first one
    that can be built at all and return (instances, measured) with what it
    really changes -- {"qa": set, "landmark": bool, "junction": bool}."""
    for attempt in range(tries):
        chosen, used = list(insts), set().union(*[_footprint(i) for i in insts]) if insts else set()
        ok = True
        for code, n in need.items():
            cands = list(pool_by_code.get(code, []))
            if attempt:
                rng.shuffle(cands)
            got = 0
            for inst in cands:
                if got == n:
                    break
                if _footprint(inst) & used:
                    continue
                if inst.get("cut"):             # park cuts may tear a park together
                    try:
                        build2(tpl, chosen + [inst], [])
                    except ValueError:
                        continue
                chosen.append(inst)
                used |= _footprint(inst)
                got += 1
            if got < n:
                ok = False
                break
        if not ok:
            return None
        try:
            cell = build2(tpl, chosen, globs)
        except ValueError:
            continue
        codes = [i["code"] for i in chosen] + [c for c, _ in globs]
        if not drawing_ok(tpl, cell):
            continue
        qa_got = changed(tpl, cell)
        if interacting:
            if qa_got is None:
                continue
            try:                # every sketch piece must still align to a base piece
                ms.sketch_feature_collection(tpl, cell)
            except KeyError:
                continue
            land, junc = gm_changed(tpl, cell)
            return chosen, {"qa": qa_got, "landmark": land, "junction": junc}
        if qa_got == expect_qa and gm_changed(tpl, cell) == gm_expected(codes):
            return chosen
    return None


def _buildable_count(tpl, insts):
    """How many of a type's instances can sit in one map together: greedy,
    non-overlapping footprints and a map that still builds (two park cuts in
    one park can overlap and tear it apart)."""
    chosen, used = [], set()
    for inst in insts:
        f = _footprint(inst)
        if f & used:
            continue
        try:
            build2(tpl, chosen + [inst], [])
        except ValueError:
            continue
        chosen.append(inst)
        used |= f
    return len(chosen)


def design(tpl, P, lv, rng, log):
    """Rows: (name, tier, need {code: n}, globs, exact, label)."""
    rows = []
    cap = {q: _buildable_count(tpl, P.get(q, [])) for q in QA_TYPES}
    L1 = {c: [(c, lv[c][0])] for c in ("G1", "G2", "G3") if lv[c]}
    L2 = {c: [(c, lv[c][1])] for c in ("G1", "G2", "G3") if len(lv[c]) > 1}
    MISSING = [("MISSING", None)]          # a global level the map has no valid strength for
    add = lambda tier, label, need=None, globs=(), exact=False: rows.append((tier, label, need or {}, list(globs), exact))
    # T1 isolation
    add("T1", "N0")
    for c in ("N1", "N2", "N3"):
        add("T1", c, globs=[(c, None)])
    add("T1", "N4", exact=True)
    for q in QA_TYPES:
        add("T1", q, {q: 1})
    for c in ("G1", "G2", "G3"):
        add("T1", f"{c}-L1", globs=L1.get(c, MISSING))
        if c in L2:
            add("T1", f"{c}-L2", globs=L2[c])
    for c in ("G4", "G5", "G6"):
        add("T1", c, {c: 1})
    # the heavy-only errors alone (answer key measured, as for the heavy tier)
    for c in HEAVY_ONLY:
        add("T1", c, {"_single": c})
    # T2 interaction
    for q in QA_TYPES + ["G4", "G5", "G6"]:
        add("T2", f"{q}x2", {q: 2})
    for i, a in enumerate(QA_TYPES):
        for b in QA_TYPES[i + 1:]:
            add("T2", f"{a}+{b}", {a: 1, b: 1})
    gm = ["G1", "G2", "G3", "G4", "G5", "G6"]

    def gpart(c):
        return ({}, L1.get(c, MISSING)) if c in ("G1", "G2", "G3") else ({c: 1}, [])
    for i, a in enumerate(gm):
        for b in gm[i + 1:]:
            na, ga = gpart(a)
            nb, gb = gpart(b)
            add("T2", f"{a}+{b}", {**na, **nb}, ga + gb)
    for q in QA_TYPES:
        for c in gm:
            n, gl = gpart(c)
            add("T2", f"{q}+{c}", {q: 1, **n}, gl)
    # T3 counts
    for n in COUNTS:
        for q in QA_TYPES:
            add(f"T3-{n}", f"{q}x{n}", {q: n})
        for gname, gl in _mix_globs(L1, L2, MISSING):
            for rep in (1, 2):
                add(f"T3-{n}", f"mix{n}-{gname}-r{rep}", _mix_need(n, rep, cap), gl)
    return rows


def _mix_globs(L1, L2, MISSING):
    return (("none", []), ("L1", L1.get("G3", L1.get("G1", MISSING))),
            ("L2", L2.get("G1", L1.get("G1", MISSING))))


def _mix_need(n, rep, cap):
    """n QA errors, round-robin over the QA types, skipping a type once its
    instances are used up (a small map has few of some types)."""
    need, k, order = {}, 0, QA_TYPES[rep % 6:] + QA_TYPES[:rep % 6]
    while sum(need.values()) < n and any(need.get(q, 0) < cap[q] for q in order):
        q = order[k % 6]
        if need.get(q, 0) < cap[q]:
            need[q] = need.get(q, 0) + 1
        k += 1
    return need if sum(need.values()) >= n else {"MIX": n}     # not enough in all: skipped


def extra_design(tpl, P, lv, log):
    """Maps added to reach ~500 (planned after all others, so the earlier
    maps keep their picks): a second single-error map per type in another
    place (-r2), a third version of the T3 mixes (r3), and a name swap or
    misplaced building paired with a local GMDA error."""
    rows = []
    cap = {q: _buildable_count(tpl, P.get(q, [])) for q in QA_TYPES}
    L1 = {c: [(c, lv[c][0])] for c in ("G1", "G2", "G3") if lv[c]}
    L2 = {c: [(c, lv[c][1])] for c in ("G1", "G2", "G3") if len(lv[c]) > 1}
    MISSING = [("MISSING", None)]
    add = lambda tier, label, need=None, globs=(): rows.append((tier, label, need or {}, list(globs), False))
    for c in QA_TYPES + ["G4", "G5", "G6"] + HEAVY_ONLY:
        add("T1", f"{c}-r2", {"_again": c})
    for n in COUNTS:
        for gname, gl in _mix_globs(L1, L2, MISSING):
            add(f"T3-{n}", f"mix{n}-{gname}-r3", _mix_need(n, 3, cap), gl)
    for c in HEAVY_ONLY:
        for g in ("G4", "G5", "G6"):
            add("T2", f"{c}+{g}", {"_pair": c, "_with": g})
    return rows


def qa_score(tpl, cell):
    """In-process estimate of the pipeline's overall QA recall against the
    control: matched relations / relations, pooled over all six measures
    (RCC / DE9IM / Connectedness over pairs non-null in either map)."""
    data_c, rc = tpl["_ctrl_rel"]
    data_s, rs = relations(tpl, cell)
    matched = total = 0
    for m, null in NULL.items():
        keys = [k for k in set(rc[m]) | set(rs[m]) if rc[m].get(k, null) != null or rs[m].get(k, null) != null]
        total += len(keys)
        matched += sum(rc[m].get(k, null) == rs[m].get(k, null) for k in keys)
    lo_c, lo_s, lr_c, lr_s = _route_rels(data_c, data_s)
    for a, b in ((rc["OPRA"], rs["OPRA"]), (lo_c, lo_s), (lr_c, lr_s)):
        keys = set(a) | set(b)
        total += len(keys)
        matched += sum(a.get(k) == b.get(k) for k in keys)
    return matched / total if total else 1.0


HEAVY_STEPS = [0.25, 0.5, 0.75, 1.0]       # share of the stack in each map


def heavy_extra(tpl):
    """Name swaps (SN, SR) and misplaced buildings (ML) that keep the
    drawing rules, computed once per base map."""
    if "_extra" not in tpl:
        tpl["_extra"] = [i for i in list(gen_SN(tpl)) + list(gen_ML(tpl))
                         if drawing_ok(tpl, build2(tpl, [i]))]
    return tpl["_extra"]


def _milder(code, s, f):
    """A whole-map distortion f (0..1) of the way from no change to s."""
    if code == "G1":
        return None if s == 180 else round(s * f, 2)
    if code == "G2":
        return round(1 - (1 - s) * f, 4)
    if code == "G3":
        return round(s * f, 4)
    if code in ("N1", "N3"):
        return round(1 - (1 - (s or 0.8)) * f, 4)
    return s


def heavy_design(tpl, P, lv, rng, log):
    """T4 heavy distortion: QA errors of every type, plus swapped street
    names (SN) and misplaced buildings (ML), stacked in one map, in
    a random order, as many as still fit together (no shared vertices or
    landmarks, every street piece still aligned to the base). Validated
    single errors go first, then the raw candidates that failed the
    single-error check -- separability does not matter here, the answer key
    is what the stack really changes. Each replicate gives four maps: the
    first 25 / 50 / 75 / 100 % of its stack. r2 adds a whole-map distortion
    (level 1). Rows as design()."""
    rows = []
    raw = P.get("_raw", {})
    # swapped street names and misplaced buildings: realistic mistakes that
    # reach the street and route relations the local errors barely touch
    extra = heavy_extra(tpl)
    log(f"   heavy-only errors: {sum(i['code'] == 'SN' for i in extra)} name swaps, "
        f"{sum(i['code'] == 'SR' for i in extra)} route-street name swaps, "
        f"{sum(i['code'] == 'ML' for i in extra)} misplaced buildings")
    ctrl_keys = set(tpl["_ctrl"]["streets"])
    light = [(c, lv[c][0]) for c in ("G3", "G1") if lv.get(c)][:1]
    for rep, globs in ((1, []), (2, light), (3, []), (4, light)):
        r = random.Random(100 + rep)
        good = [i for q in QA_TYPES for i in P.get(q, [])] + list(extra)
        ids = {id(i) for i in good}
        rest = [i for q in QA_TYPES for i in raw.get(q, []) if id(i) not in ids]
        r.shuffle(good)
        r.shuffle(rest)
        chosen, used, touched, touched_h = [], set(), set(), set()
        for inst in good + rest:
            f = _footprint(inst)
            if f & used:
                continue
            # a misplaced building shares no feature with another error; a
            # name swap may (a street drawn short can also get the wrong name)
            t = _touch(inst) if inst["code"] not in ("SN", "SR") else set()
            if t & (touched if inst["code"] == "ML" else touched_h):
                continue
            try:
                cell = build2(tpl, chosen + [inst], globs)
                ms.sketch_feature_collection(tpl, cell)     # pieces still align
            except (ValueError, KeyError):
                continue
            if set(cell["streets"]) != ctrl_keys:
                continue                                # no street piece lost or added
            if not drawing_ok(tpl, cell):
                continue
            chosen.append(inst)
            used |= f
            touched |= t
            if inst["code"] == "ML":
                touched_h |= t
        if not chosen:
            continue
        counts = {}
        for x in chosen:
            counts[x["code"]] = counts.get(x["code"], 0) + 1
        log(f"   heavy r{rep}: {len(chosen)} errors stacked {dict(sorted(counts.items()))}")
        for share in HEAVY_STEPS:
            n = max(1, round(share * len(chosen)))
            part = chosen[:n]
            score = qa_score(tpl, build2(tpl, part, globs))
            rows.append(("T4", f"h{int(share * 100)}-r{rep}", {"_heavy": part, "_score": score}, globs, False))
            log(f"   heavy h{int(share * 100)}-r{rep}: {n} errors, estimated QA {score:.3f}")
    return rows


def expected(need, globs):
    codes = set(need) | {c for c, _ in globs}
    qa = set().union(*[QA_OF.get(c, set()) for c in codes])
    land, junc = bool(codes & LANDMARK_GMDA), bool(codes & JUNCTION_GMDA)
    cls = {(False, False): "none", (True, False): "QA", (False, True): "GMDA",
           (True, True): "both"}[(bool(qa), land or junc)]
    return cls, qa, land, junc


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def prepare(tpl):
    _CURRENT["tpl"] = tpl
    tpl["_seq"] = ms.route_sequence(tpl)
    tpl["_ctrl"] = build2(tpl)
    tpl["_ctrl_rel"] = relations(tpl, tpl["_ctrl"])
    tpl["_base_fc"] = _fc(tpl, ms.build(tpl, [("N0", 0, None)], schematized=False), False)
    tpl["_ctrl_gm"] = gmda(tpl, tpl["_ctrl"])
    return tpl


def write(tpl, out, seed=7):
    t_start = time.time()
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    rng = random.Random(seed)
    prepare(tpl)
    log(f"== base map {tpl['name']}")
    P = pools(tpl, rng, log)
    lv = global_levels(tpl, log)
    base = ms.build(tpl, [("N0", 0, None)], schematized=False)
    ms.render(tpl, base, os.path.join(out, "basemap.png"), clean=True)
    json.dump(ms.base_feature_collection(tpl), open(os.path.join(out, "basemap.png.geojson"), "w"))
    alignment, rows, skipped = {}, [], []
    plan = design(tpl, P, lv, rng, log) + heavy_design(tpl, P, lv, rng, log)
    n_first = len(plan)
    plan += extra_design(tpl, P, lv, log)
    picked = {}                     # map name -> its instances

    def measured(insts, globs, intended):
        """Answer key measured on the map; separable when it changes exactly
        what its error types are meant to."""
        cell = build2(tpl, insts, globs)
        qa = changed(tpl, cell)
        land, junc = gm_changed(tpl, cell)
        cls = {(False, False): "none", (True, False): "QA", (False, True): "GMDA",
               (True, True): "both"}[(bool(qa), land or junc)]
        return cell, cls, qa, land, junc, "separable" if (cls, qa, land, junc) == intended else "interacting"
    for i, (tier, label, need, globs, exact) in enumerate(plan):
        name = f"{tpl['name']}_{tier}_{label}"
        if i == n_first:
            rng = random.Random(seed + 1)       # the added maps: own stream
        if "_again" in need:
            # the same error type as the T1 map, somewhere else on the map
            code = need["_again"]
            first = picked.get(f"{tpl['name']}_T1_{code}", [])
            foot = set().union(*[_footprint(x) for x in first]) if first else set()
            intended = expected({code: 1}, globs)
            if code in HEAVY_ONLY:
                cands = [x for x in heavy_extra(tpl) if x["code"] == code and not (_footprint(x) & foot)]
                insts = [random.Random(f"{tpl['name']}-{code}-2").choice(cands)] if cands else None
            else:
                alt = {code: [x for x in P.get(code, []) if not (_footprint(x) & foot)]}
                insts = _combine(tpl, [], globs, intended[1], rng, alt, {code: 1})
            if not first or not insts:
                skipped.append({"sketch": name, "tier": tier, "need": json.dumps({code: 1}),
                                "pool": "no second valid instance"})
                log(f"   skip {name}: no second valid {code}")
                continue
            if code in HEAVY_ONLY:
                cell, cls, qa, land, junc, group = measured(insts, globs, intended)
            else:
                cls, qa, land, junc = intended
                group = "separable"
                cell = build2(tpl, insts, globs)
        elif "_pair" in need:
            # the T1 name swap / misplaced building plus a local GMDA error
            code, g = need["_pair"], need["_with"]
            first = picked.get(f"{tpl['name']}_T1_{code}")
            got = _combine(tpl, first, globs, None, rng, P, {g: 1}, tries=30, interacting=True) if first else None
            if got is None:
                skipped.append({"sketch": name, "tier": tier, "need": json.dumps({code: 1, g: 1}),
                                "pool": "no valid combination"})
                log(f"   skip {name}: no valid {code} + {g}")
                continue
            insts = got[0]
            intended = expected({code: 1, g: 1}, globs)
            cell, cls, qa, land, junc, group = measured(insts, globs, intended)
        elif "_single" in need:
            code = need["_single"]
            cands = [i for i in heavy_extra(tpl) if i["code"] == code]
            if not cands:
                skipped.append({"sketch": name, "tier": tier, "need": json.dumps({code: 1}), "pool": "no valid instance"})
                log(f"   skip {name}: no valid {code}")
                continue
            # own random stream, so the other maps keep their picks
            insts = [random.Random(f"{tpl['name']}-{code}").choice(cands)]
            intended = expected({code: 1}, globs)
            cell, cls, qa, land, junc, group = measured(insts, globs, intended)
        elif "_heavy" in need:
            insts = need["_heavy"]
            codes = {x["code"] for x in insts}
            intended = expected({c: 1 for c in codes}, globs)
            cell = build2(tpl, insts, globs)
            qa = changed(tpl, cell)
            land, junc = gm_changed(tpl, cell)
            cls = {(False, False): "none", (True, False): "QA", (False, True): "GMDA",
                   (True, True): "both"}[(bool(qa), land or junc)]
            group = "heavy"
        elif any(c == "MISSING" for c, _ in globs):
            skipped.append({"sketch": name, "tier": tier, "need": json.dumps(need), "pool": "no valid global strength"})
            log(f"   skip {name}: no valid global strength")
            continue
        else:
            cls, qa, land, junc = expected(need, globs)
            intended = (cls, qa, land, junc)
            group = "separable"
        if group == "heavy" or {"_single", "_again", "_pair"} & set(need):
            pass
        elif exact:
            cell, insts = ms.build(tpl, [("N4", 0, None)]), []
        else:
            insts = _combine(tpl, [], globs, qa, rng, P, need) if need else []
            if not need and globs:
                # whole-map distortions only: each was validated alone, a
                # pair can still interact (e.g. squash + shear turn an OPRA
                # sector); then it joins the interacting group as measured
                c0 = build2(tpl, [], globs)
                for f in (0.75, 0.5):
                    if drawing_ok(tpl, c0):
                        break
                    milder = [(c, _milder(c, s, f)) for c, s in globs]
                    if any(s is None for _, s in milder):
                        break
                    c1 = build2(tpl, [], milder)
                    if drawing_ok(tpl, c1):
                        globs, c0 = milder, c1
                        cls, qa, land, junc = expected(need, globs)
                        intended = (cls, qa, land, junc)
                        log(f"   {name}: milder whole-map distortion {globs}")
                if not drawing_ok(tpl, c0):
                    skipped.append({"sketch": name, "tier": tier, "need": "{}",
                                    "pool": "breaks the drawing rules (road band / two-piece join)"})
                    log(f"   skip {name}: breaks the drawing rules")
                    continue
                q0, (l0, j0) = changed(tpl, c0), gm_changed(tpl, c0)
                if q0 is not None and (q0, l0, j0) != (qa, land, junc):
                    group, qa, land, junc = "interacting", q0, l0, j0
                    cls = {(False, False): "none", (True, False): "QA", (False, True): "GMDA",
                           (True, True): "both"}[(bool(qa), land or junc)]
                    log(f"   interacting {name}: intended QA {sorted(intended[1])}, measured {sorted(qa)}")
            if insts is None and need and "MIX" not in need:
                # enough errors, but none of their combinations reads as the
                # sum of its parts: keep one as an interacting-errors map,
                # with what it really changes as the answer
                got = _combine(tpl, [], globs, qa, rng, P, need, tries=30, interacting=True)
                if got is not None:
                    insts, meas = got
                    group = "interacting"
                    qa, land, junc = meas["qa"], meas["landmark"], meas["junction"]
                    cls = {(False, False): "none", (True, False): "QA", (False, True): "GMDA",
                           (True, True): "both"}[(bool(qa), land or junc)]
                    log(f"   interacting {name}: intended QA {sorted(intended[1])}, measured {sorted(qa)}; "
                        f"landmark {intended[2]}->{land}, junction {intended[3]}->{junc}")
            if insts is None:
                have = {c: len(P.get(c, [])) for c in need}
                skipped.append({"sketch": name, "tier": tier, "need": json.dumps(need), "pool": json.dumps(have)})
                log(f"   skip {name}: need {need}, pools {have}")
                continue
            cell = build2(tpl, insts, globs)
        ms.render(tpl, cell, os.path.join(out, name + ".png"), seed=2000 + i, plain=True)
        fc, al = ms.sketch_feature_collection(tpl, cell)
        json.dump(fc, open(os.path.join(out, name + ".png.geojson"), "w"))
        alignment[name + ".png"] = al
        picked[name] = list(insts)
        counts = {}
        for inst in insts:
            counts[inst["code"]] = counts.get(inst["code"], 0) + 1
        rows.append({"sketch": name, "base": tpl["name"], "level": tier, "edits": label,
                     "n_QA_errors": sum(v for c, v in counts.items() if c in QA_OF),
                     "counts": " ".join(f"{c}:{v}" for c, v in sorted(counts.items())),
                     "globals": " ".join(f"{c}:{s}" for c, s in globs),
                     "instances": " | ".join(f"{x['code']} {x['label']}" for x in insts),
                     "group": group,
                     "estimated_QA_recall": f"{need['_score']:.3f}" if "_score" in need else "",
                     "class": cls, "expected_QA": " ".join(sorted(qa)),
                     "expected_landmark_GMDA": "changes" if land else "same",
                     "expected_junction_GMDA": "changes" if junc else "same",
                     # what the errors would change if they were separable
                     # (same as expected_* in the separable group)
                     "intended_class": intended[0], "intended_QA": " ".join(sorted(intended[1])),
                     "intended_landmark_GMDA": "changes" if intended[2] else "same",
                     "intended_junction_GMDA": "changes" if intended[3] else "same"})
    json.dump(alignment, open(os.path.join(out, "alignment.json"), "w"))
    json.dump(GMDA_TOL, open(os.path.join(out, "gmda_tolerance.json"), "w"), indent=1)
    with open(os.path.join(out, "answer_key.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "skipped.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sketch", "tier", "need", "pool"])
        w.writeheader()
        w.writerows(skipped)
    log(f"   {len(rows)} sketch maps, {len(skipped)} skipped, {time.time() - t_start:.0f}s")
    logf.close()


def main():
    wanted = sys.argv[1:] or ["S", "M", "L"]
    tpls = stp.chosen_templates()
    for name in wanted:
        tpl = stp.with_schematic(tpls[name])
        write(tpl, os.path.join(OUT, name))


if __name__ == "__main__":
    main()
