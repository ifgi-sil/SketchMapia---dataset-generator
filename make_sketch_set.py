#!/usr/bin/env python3
"""
QA-GMDA sketch map test set (design: "QA-GMDA sketch map test set" page).

Every sketch map is built from a base map TEMPLATE and a list of EDITS:

  QA error types (each changes one QA measure; no bounding box or junction moves)
    Q1  wrong block      route detours between its junctions around a landmark  -> Left/Right
    Q2  disconnected     a street drawn stopping short of a >=4-way junction    -> Connectivity + OPRA
    Q3  park outline     park drawn around the landmark inside it               -> RCC
    Q4  contact          a street bows around a landmark it touches             -> DE-9IM
    Q5  dead-end angle   a dead-end lane leaves at an angle in another bin      -> OPRA
    Q6  corner bulge     the route segment after a turn bulges towards the
                         landmark inside the corner                             -> Linear ordering
  GMDA distortion types
    G1  rotation (whole map)          G4  landmark nudged within its block
    G2  anisotropic scale (whole map) G5  a junction slides along a straight street
    G3  shear (whole map)             G6  one irregular landmark rotated / scaled / sheared
  None transforms
    N0  control   N1  uniform scale   N2  translation   N3  N1 + N2
    N4  irregular landmark simplified to its bounding box

A template names two SLOTS for every local edit type; level-1 and level-3
sketches use slot 1, level 2 uses both. Slots are placed so that edits in
different slots never interact.

Coordinates: SketchMapia editor space, x in [0, 850], y in [0, 600], y up.
"""
from __future__ import annotations

import math
import os
import sys
from copy import deepcopy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_discriminator_sketchmaps as g          # drawing + geometry helpers

rect = g.rect
CENTRE = (425.0, 300.0)


# ---------------------------------------------------------------------------
# TEMPLATE S (small): irregular street network, route with two turns
# ---------------------------------------------------------------------------
# The base map is realistic: junctions at irregular positions, every street
# piece gently curved, oblique junction angles, buildings and parks with
# irregular outlines. Sketches schematize it (see schematize()).
def _u_outline(park, inner, gap=12.0):
    """Park drawn around (not over) the landmark inside it, same bounding
    box: a U-shape open at the top whose notch holds the landmark."""
    xs, ys = zip(*park)
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    kxs, kys = zip(*inner)
    kx0, ky0, kx1 = min(kxs), min(kys), max(kxs)
    return [(x0, y0), (x1, y0), (x1, y1), (kx1 + gap, y1), (kx1 + gap, ky0 - gap),
            (kx0 - gap, ky0 - gap), (kx0 - gap, y1), (x0, y1)]


def _curve(a, b, bend, n=8):
    """Gently curved street from a to b: a quadratic arc whose midpoint is
    `bend` units to the left of the chord a->b (negative: to the right).
    End points are exact, so junctions stay where they are."""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
    ctrl = (a + b) / 2 + nrm * 2 * bend
    pts = []
    for i in range(n + 1):
        t = i / n
        p = (1 - t) ** 2 * a + 2 * (1 - t) * t * ctrl + t ** 2 * b
        pts.append((round(float(p[0]), 2), round(float(p[1]), 2)))
    pts[0], pts[-1] = tuple(map(float, a)), tuple(map(float, b))
    return pts


def _chain(*legs):
    """Join curved legs [(a, b, bend), ...] into one polyline."""
    out = []
    for a, b, bend in legs:
        c = _curve(a, b, bend)
        out.extend(c if not out else c[1:])
    return out


def _cross2(u, v):
    """z-component of the cross product of two 2-D vectors."""
    return float(u[0] * v[1] - u[1] * v[0])


def _along(a, b, t, off):
    """Point at fraction t along chord a->b, `off` units to its left."""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
    p = a + d * t + nrm * off
    return (round(float(p[0]), 2), round(float(p[1]), 2))


# Irregular footprints that fill their bounding box exactly (every side of
# the box is touched), so the bounding box -- all landmark GMDA sees -- is
# the given box. variant picks the shape.
def irregular(cx, cy, w, h, variant=0):
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    shapes = [
        # notch in the top-right corner
        [(x0, y0), (x1, y0), (x1, y0 + 0.62 * h), (x1 - 0.3 * w, y0 + 0.62 * h),
         (x1 - 0.3 * w, y1), (x0, y1)],
        # bevelled lower-left corner and a step on the top
        [(x0 + 0.25 * w, y0), (x1, y0), (x1, y1), (x0 + 0.45 * w, y1),
         (x0 + 0.45 * w, y0 + 0.8 * h), (x0, y0 + 0.8 * h), (x0, y0 + 0.3 * h)],
        # L-shape
        [(x0, y0), (x1, y0), (x1, y0 + 0.4 * h), (x0 + 0.4 * w, y0 + 0.4 * h),
         (x0 + 0.4 * w, y1), (x0, y1)],
        # pentagon-like
        [(x0, y0), (x0 + 0.7 * w, y0), (x1, y0 + 0.45 * h), (x0 + 0.6 * w, y1),
         (x0, y0 + 0.85 * h)],
    ]
    return [(round(x, 2), round(y, 2)) for x, y in shapes[variant % len(shapes)]]


def _touching(p, w, h, side):
    """Irregular building with vertex p on a street, extending to `side`
    ('east' or 'west'); p is the only point it shares with the street."""
    x, y = p
    s = 1 if side == "east" else -1
    return [(x, y), (round(x + s * w, 2), round(y - 0.15 * h, 2)),
            (round(x + s * w, 2), round(y + 0.75 * h, 2)),
            (round(x + s * 0.35 * w, 2), round(y + 0.85 * h, 2)),
            (round(x + s * 0.12 * w, 2), round(y + 0.4 * h, 2))]


def make_template_small():
    J = {"J1": (70.0, 115.0), "J2": (295.0, 90.0), "J3": (545.0, 120.0), "J4": (765.0, 95.0),
         "J5": (80.0, 300.0), "J6": (300.0, 282.0), "J7": (528.0, 306.0), "J8": (790.0, 268.0),
         "J9": (92.0, 472.0), "J10": (318.0, 490.0), "J11": (505.0, 470.0), "J12": (755.0, 492.0)}
    D1_END = (324.0, 550.0)       # OPRA angle with North St ~270 deg, mid-bin
    D2_END = _along(J["J7"], J["J8"], 1.25, 0.0)          # straight on from Main St

    def kink(a, b, off):
        """Street from a to b with one bend in the middle, `off` units to the
        left of the chord (0: straight)."""
        return [a, _along(a, b, 0.5, off), b] if off else [a, b]

    def chain(*legs):
        out = []
        for a, b, off in legs:
            piece = kink(a, b, off)
            out.extend(piece if not out else piece[1:])
        return out

    # touching buildings: a vertex of the (straight) street itself
    p_t1 = _along(J["J5"], J["J9"], 0.35, 0.0)            # on West Ave, north piece
    p_t2 = _along(J["J4"], J["J8"], 0.42, 0.0)            # on East Ave, south piece
    # dead-end lanes off non-route streets (T-junctions, as in real maps)
    lane1_at = _along(J["J10"], J["J11"], 0.5, 0.0)       # off North St, going south
    # a short diagonal street cutting the north-west corner
    # Hill Rd at ~225 deg: OPRA mid-bin against both North St (~220) and West Ave (~139)
    dg_a = _along(J["J5"], J["J9"], 0.805, 0.0)           # on West Ave
    dg_b = _along(J["J9"], J["J10"], 0.15, 0.0)           # on North St
    lane2_at = _along(J["J8"], J["J12"], 0.5, 0.0)        # off East Ave, going west
    west_ave = [J["J1"], J["J5"], p_t1, dg_a, J["J9"]]
    east_ave = [J["J4"], p_t2, J["J8"], lane2_at, J["J12"]]
    streets = {
        "LN1": [lane1_at, _along(J["J10"], J["J11"], 0.5, -58.0)],  # T-streets first
        "DG": [dg_a, dg_b],
        "LN2": [lane2_at, _along(J["J8"], J["J12"], 0.5, 48.0)],
        "V2a": [J["J2"], J["J6"]],
        "V2b": kink(J["J6"], J["J10"], 6.0),
        "V3a": [J["J3"], J["J7"]],
        "V3b": [J["J7"], J["J11"]],                       # route
        "H2a": [J["J5"], J["J6"], J["J7"]],               # route
        "H2b": kink(J["J7"], J["J8"], -7.0),
        "D1": [J["J10"], D1_END],
        "D2": [J["J8"], D2_END],
        "H1": chain((J["J1"], J["J2"], 0.0), (J["J2"], J["J3"], -8.0), (J["J3"], J["J4"], 0.0)),
        "H3a": [J["J9"], dg_b, J["J10"], lane1_at, J["J11"]],
        "H3b": [J["J11"], J["J12"]],                      # route
        "V1": west_ave,
        "V4": east_ave,
    }
    # landmarks (irregular, bounding box = the given box)
    def box_at(a, b, t, off, w, h, v):
        cx, cy = _along(J[a], J[b], t, off)
        return irregular(cx, cy, w, h, v)
    lm = {
        # Q1 slot 1 (north of route seg 1). With B1 and T1 placed so the Q1
        # detour around it stays > 40 from every other landmark: route
        # landmarks are the union of both maps' near-route selections, and
        # a detour passing close to another building would add it.
        "W1": box_at("J5", "J6", 0.6, 26.0, 56.0, 22.0, 0),
        # G4 slot 1 (south of route seg 2): > 40 from route seg 1 (Left/Right
        # misreads a landmark beyond the end of a curved segment) and clear
        # of C1 along the route
        "S1": box_at("J6", "J7", 0.42, -25.0, 40.0, 22.0, 1),
        "C1": box_at("J6", "J7", 0.65, 19.0, 50.0, 16.0, 3),    # Q6 slot 1 (inside turn 1)
        "C2": box_at("J7", "J11", 0.7, -19.0, 20.0, 24.0, 0),   # Q6 slot 2 (inside turn 2)
        "W2": box_at("J11", "J12", 0.5, 26.0, 56.0, 22.0, 2),   # Q1 slot 2 (north of route seg 4)
        "T1": _touching(p_t1, 38.0, 40.0, "east"),              # Q4 slot 1 (touching West Ave)
        "T2": _touching(p_t2, 36.0, 40.0, "west"),              # Q4 slot 2 (touching East Ave)
        "K1": irregular(188.0, 172.0, 40.0, 34.0, 3),           # Q3 slot 1 (inside P1)
        "K2": irregular(645.0, 185.0, 44.0, 38.0, 1),           # Q3 slot 2 (inside P2)
        "B1": irregular(190.0, 415.0, 56.0, 46.0, 1),           # G4 slot 2
        "I1": irregular(650.0, 372.0, 100.0, 72.0, 2),          # G6 / N4 slot 1 (L-shape)
        "I2": irregular(410.0, 178.0, 108.0, 62.0, 3),          # G6 / N4 slot 2
    }
    parks = {
        "P1": [(108.0, 140.0), (190.0, 128.0), (268.0, 136.0), (262.0, 220.0), (170.0, 228.0),
               (112.0, 214.0)],
        "P2": [(586.0, 140.0), (700.0, 146.0), (706.0, 236.0), (640.0, 242.0), (590.0, 226.0)],
    }

    # --- slots (coordinates in the schematized sketch: straight pieces) ---
    def bbox(r):
        xs, ys = zip(*r)
        return min(xs), min(ys), max(xs), max(ys)

    def detour_left(a, b, ring, clear=16.0):
        """Route piece a->b redrawn around `ring` on its left side, between
        the same junctions: the building ends up on the right."""
        x0, y0, x1, y1 = bbox(ring)
        A, B = np.array(a, float), np.array(b, float)
        d = (B - A) / np.linalg.norm(B - A)
        ts = [float(np.dot(np.array(p, float) - A, d)) for p in ring]
        offs = [float(_cross2(d, np.array(p, float) - A)) for p in ring]
        t0, t1, top = min(ts) - clear, max(ts) + clear, max(offs) + clear
        L = np.linalg.norm(B - A)
        return [tuple(a), _along(a, b, t0 / L, 0.0), _along(a, b, t0 / L, top),
                _along(a, b, t1 / L, top), _along(a, b, t1 / L, 0.0), tuple(b)]

    def corner_far(ring, prev_a, prev_b, next_a, next_b):
        """Corner of the ring's bounding box (the shape the sketch draws)
        that is farthest from the segment it belongs to and nearest the next
        route segment: the corner a bulging next segment comes close to."""
        def dist(p, a_, b_):
            A, B = np.array(a_, float), np.array(b_, float)
            d = (B - A) / np.linalg.norm(B - A)
            return abs(float(_cross2(d, np.array(p, float) - A)))
        return max(rect(*bbox(ring)), key=lambda p: dist(p, prev_a, prev_b) - dist(p, next_a, next_b))

    c1_corner = corner_far(lm["C1"], J["J6"], J["J7"], J["J7"], J["J11"])
    c2_corner = corner_far(lm["C2"], J["J7"], J["J11"], J["J11"], J["J12"])
    q6_1 = [J["J7"], (round(c1_corner[0] + 13.0, 2), round(c1_corner[1] + 4.0, 2)),
            _along(J["J7"], J["J11"], 0.35, 0.0), J["J11"]]
    q6_2 = [J["J11"], (round(c2_corner[0] + 4.0, 2), round(c2_corner[1] + 12.0, 2)),
            _along(J["J11"], J["J12"], 0.3, 0.0), J["J12"]]
    # touching building's contact vertex stays; the bow avoids it
    def bow(a, p, b, side, by=18.0):
        s = -1 if side == "west" else 1
        return [a, (p[0], p[1] - 30.0), (p[0] + s * by, p[1] - 15.0), (p[0] + s * by, p[1] + 40.0),
                (p[0], p[1] + 55.0), b]

    slots = {
        "Q1": [{"street": "H2a", "coords": detour_left(J["J5"], J["J6"], lm["W1"])[:-1] + [J["J6"], J["J7"]]},
               {"street": "H3b", "coords": detour_left(J["J11"], J["J12"], lm["W2"])}],
        "Q2": [{"street": "V2b", "end": 0, "short": 25.0},
               {"street": "V3a", "end": -1, "short": 25.0}],
        "Q3": [{"park": "P1", "inner": "K1"}, {"park": "P2", "inner": "K2"}],
        "Q4": [{"street": "V1", "coords": [J["J1"], J["J5"]] + bow(J["J5"], p_t1, dg_a, "west")[1:] + [J["J9"]]},
               {"street": "V4", "coords": bow(J["J4"], p_t2, J["J8"], "east") + [lane2_at, J["J12"]]}],
        # Q5 directions chosen mid-bin under every whole-map distortion and
        # at least 35 deg from the other streets at the junction
        "Q5": [{"street": "D1", "coords": [J["J10"], (258.55, 543.53)]},
               {"street": "D2", "coords": [J["J8"], (730.9, 221.83)]}],
        "Q6": [{"street": "V3b", "coords": q6_1}, {"street": "H3b", "coords": q6_2}],
        "G4": [{"landmark": "S1", "move": (-16.0, -5.0)}, {"landmark": "B1", "move": (18.0, 14.0)}],
        "G5": [{"point": J["J2"], "to": _along(J["J2"], J["J3"], 25.0 / np.linalg.norm(np.subtract(J["J3"], J["J2"])), 0.0)},
               {"point": J["J3"], "to": _along(J["J3"], J["J2"], 25.0 / np.linalg.norm(np.subtract(J["J3"], J["J2"])), 0.0)}],
        "G6": [{"landmark": "I1"}, {"landmark": "I2"}],
        "N4": [{"landmark": "I1"}, {"landmark": "I2"}],
    }
    return {
        "name": "S",
        "streets": streets,
        "street_names": {"V2a": "First Ln", "V2b": "First Ln", "V3a": "Second Ln",
                         "V3b": "Second Ln", "H2a": "Main St", "H2b": "Main St",
                         "D1": "Mill Ln", "D2": "Quay Ln", "H1": "South St",
                         "H3a": "North St", "H3b": "North St", "V1": "West Ave",
                         "V4": "East Ave", "LN1": "Rose Ln", "LN2": "Elm Ln", "DG": "Hill Rd"},
        "route": ["H2a", "V3b", "H3b"],
        "landmarks": lm,
        "landmark_names": {"W1": "Bakery", "S1": "Shop", "C1": "Pharmacy", "C2": "Florist",
                           "W2": "Bank", "T1": "Kiosk", "T2": "Garage", "K1": "Cafe",
                           "K2": "Pavilion", "B1": "Library", "I1": "School", "I2": "Museum"},
        "parks": parks,
        "park_names": {"P1": "Park", "P2": "Garden"},
        "slots": slots,
    }


TEMPLATE_S = make_template_small()
TEMPLATES = {"S": TEMPLATE_S}


# ---------------------------------------------------------------------------
# EDITS
# ---------------------------------------------------------------------------
def _cell(tpl):
    return {"streets": deepcopy(tpl["streets"]),
            "landmarks": deepcopy(tpl["landmarks"]),
            "parks": deepcopy(tpl["parks"]),
            "water": deepcopy(tpl.get("water", {}))}


def _polys(cell):
    return (list(cell["landmarks"].values()) + list(cell["parks"].values())
            + list(cell.get("water", {}).values()))


def is_route(tpl, k):
    """Route membership: the template's route lists whole street keys (old
    template S) or piece keys ('Main St#2', templates from sketch_templates)."""
    return k in tpl["route"] or _base_key(k) in tpl["route"]


def _shorten(coords, end, by):
    c = [list(p) for p in coords]
    if end == 0:
        (x0, y0), (x1, y1) = c[0], c[1]
    else:
        (x0, y0), (x1, y1) = c[-1], c[-2]
    d = math.hypot(x1 - x0, y1 - y0)
    p = (x0 + (x1 - x0) * by / d, y0 + (y1 - y0) * by / d)
    if end == 0:
        c[0] = list(p)
    else:
        c[-1] = list(p)
    return [tuple(q) for q in c]


def _centroid(ring):
    xs, ys = zip(*ring)
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _bbox_rect(ring):
    xs, ys = zip(*ring)
    return rect(min(xs), min(ys), max(xs), max(ys))


def apply_local(cell, tpl, code, slot, strength=None):
    """Apply one local edit (QA type, G4-G6 or N4) in a slot to an unsplit cell."""
    s = tpl["slots"][code][slot]
    st, lm, pk = cell["streets"], cell["landmarks"], cell["parks"]
    if code in ("Q1", "Q4", "Q5", "Q6"):
        st[s["street"]] = list(s["coords"])
    elif code == "Q2":
        st[s["street"]] = _shorten(st[s["street"]], s["end"], s["short"])
    elif code == "Q3":
        pk[s["park"]] = _u_outline(pk[s["park"]], lm[s["inner"]])
    elif code == "G4":
        dx, dy = s["move"]
        lm[s["landmark"]] = g.translate(lm[s["landmark"]], dx, dy)
    elif code == "G5":
        # Every street ending at the junction moves its end there; the street
        # the junction slides along gets the new point as a vertex during
        # contact detection (add_contact_vertices), so it stays connected.
        old, new = tuple(s["point"]), tuple(s["to"])
        for k, c in st.items():
            st[k] = [new if tuple(p) == old else p for p in c]
    elif code == "G6":
        ring = lm[s["landmark"]]
        cx, cy = _centroid(ring)
        kind, val = strength
        if kind == "rotate":
            lm[s["landmark"]] = g.rotate_about(ring, val, cx=cx, cy=cy)
        elif kind == "scale":
            lm[s["landmark"]] = g.scale_about(ring, val, val, cx=cx, cy=cy)
        elif kind == "shear":
            lm[s["landmark"]] = g.shear_y(ring, val, x0=cx)
    elif code == "N4":
        pass        # N4 = the base map's exact geometry: build() skips schematize()
    else:
        raise ValueError(code)
    return cell


def global_fn(code, strength):
    """Point transform for a whole-map edit (G1-G3, N1-N3)."""
    if code == "G1":
        if strength == 180:
            return g.rotate_180
        return lambda p: g.rotate_about(p, strength, scale=0.85)
    if code == "G2":
        return lambda p: g.scale_about(p, strength, 1.0)
    if code == "G3":
        return lambda p: g.shear_y(p, strength)
    if code == "N1":
        f = strength or 0.8
        return lambda p: g.scale_about(p, f, f)
    if code == "N2":
        return lambda p: g.translate(p, 30.0, -20.0)
    if code == "N3":
        f = strength or 0.8
        return lambda p: g.translate(g.scale_about(p, f, f), 30.0, -20.0)
    raise ValueError(code)


GLOBAL = {"G1", "G2", "G3", "N1", "N2", "N3"}


def split_at_junctions(streets):
    """Split each street at interior vertices that are another street's end
    point (the SketchMapia drawing convention). Pieces are numbered along the
    street's own line ('#0' at its first point), so an edit that reshapes a
    piece never renumbers it, and sketch keys always match the base map's."""
    endpoints = {tuple(c[0]) for c in streets.values()} | {tuple(c[-1]) for c in streets.values()}
    out = {}
    for k, coords in streets.items():
        own = {tuple(coords[0]), tuple(coords[-1])}
        pieces, cur = [], [coords[0]]
        for p in coords[1:-1]:
            cur.append(p)
            if tuple(p) in endpoints and tuple(p) not in own:
                pieces.append(cur)
                cur = [p]
        cur.append(coords[-1])
        pieces.append(cur)
        if len(pieces) == 1:
            out[k] = pieces[0]
        else:
            for i, piece in enumerate(pieces):
                out[f"{k}#{i}"] = piece
    return out


def schematize(cell):
    """How a sketcher simplifies the base map, applied to every sketch:
      * streets are straightened between their junctions, keeping any point
        where a building touches them;
      * buildings that touch no street, and parks, become their bounding-box
        rectangle.
    Junctions, bounding boxes and street ends stay where they are, so neither
    GMDA nor OPRA nor any contact changes."""
    polys = list(cell["landmarks"].values()) + list(cell["parks"].values())
    streets = g.add_contact_vertices(cell["streets"], polys)
    ends = {tuple(c[0]) for c in streets.values()} | {tuple(c[-1]) for c in streets.values()}
    poly_pts = {tuple(p) for ring in polys for p in ring}
    kept, contacts = {}, set()
    for k, coords in streets.items():
        keep = [coords[0]]
        for p in coords[1:-1]:
            if tuple(p) in ends or tuple(p) in poly_pts:
                keep.append(p)
                if tuple(p) in poly_pts:
                    contacts.add(tuple(p))
        keep.append(coords[-1])
        kept[k] = keep
    lms = {k: (ring if any(tuple(p) in contacts for p in ring) else _bbox_rect(ring))
           for k, ring in cell["landmarks"].items()}
    parks = {k: _bbox_rect(ring) for k, ring in cell["parks"].items()}
    return {"streets": kept, "landmarks": lms, "parks": parks, "water": deepcopy(cell.get("water", {}))}


def build(tpl, edits, schematized=True):
    """edits: list of (code, slot, strength). The base map is schematized
    (unless N4 or schematized=False), then local edits are applied, then
    contacts and splitting at junctions, then any whole-map transform (so
    piece keys are the same as on the base map)."""
    cell = _cell(tpl)
    if schematized and not any(code == "N4" for code, _, _ in edits):
        cell = deepcopy(tpl["schematic"]) if "schematic" in tpl else schematize(cell)
    globs = []
    for code, slot, strength in edits:
        if code in GLOBAL:
            globs.append((code, strength))
        elif code not in ("N0", "N4"):
            apply_local(cell, tpl, code, slot, strength)
    cell["streets"] = split_at_junctions(g.add_contact_vertices(cell["streets"], _polys(cell)))
    for code, strength in globs:
        fn = global_fn(code, strength)
        cell = {"streets": {k: fn(v) for k, v in cell["streets"].items()},
                "landmarks": {k: fn(v) for k, v in cell["landmarks"].items()},
                "parks": {k: fn(v) for k, v in cell["parks"].items()},
                "water": {k: fn(v) for k, v in cell.get("water", {}).items()}}
    return cell


# ---------------------------------------------------------------------------
# GEOJSON (SketchMapia conventions) and route order
# ---------------------------------------------------------------------------
def _items(cell):
    for k, c in cell["streets"].items():
        yield k, c, "street"
    for k, c in cell["parks"].items():
        yield k, c, "park"
    for k, c in cell.get("water", {}).items():
        yield k, c, "water"
    for k, c in cell["landmarks"].items():
        yield k, c, "landmark"


def _base_key(k):
    return k.split("#", 1)[0]


def route_sequence(tpl):
    """Route order (1, 2, ...) per route piece key, from the BASE map: route
    keys in travel order, and within a key its pieces along the key's line.
    Sketches copy it, as alignment does in the app."""
    base = build(tpl, [("N0", 0, None)], schematized=False)
    if all(k in base["streets"] for k in tpl["route"]):      # piece keys, in travel order
        return {k: i + 1 for i, k in enumerate(tpl["route"])}
    seq, n = {}, 0
    for key in tpl["route"]:
        line = tpl["streets"][key]
        start = np.array(line[0], float)
        pieces = [k for k in base["streets"] if _base_key(k) == key]
        pieces.sort(key=lambda k: np.linalg.norm(np.array(base["streets"][k][0], float) - start))
        for k in pieces:
            n += 1
            seq[k] = n
    return seq


def base_ids(tpl):
    base = build(tpl, [("N0", 0, None)], schematized=False)
    return {k: i + 1 for i, (k, _, _) in enumerate(_items(base))}


def _props(kind, tpl, k, seq):
    on_route = is_route(tpl, k) if kind == "street" else False
    return {"isRoute": "Yes" if on_route else None,
            "feat_type": {"park": "park", "water": "water", "landmark": "Landmark"}.get(kind),
            "otype": "Line" if kind == "street" else "Polygon",
            "selected": False}, (seq.get(k) if is_route else None)


def base_feature_collection(tpl):
    ids, seq = base_ids(tpl), route_sequence(tpl)
    feats = []
    for k, coords, kind in _items(build(tpl, [("N0", 0, None)], schematized=False)):
        p, order = _props(kind, tpl, k, seq)
        p.update({"id": ids[k], "RouteSeqOrder": order if p["isRoute"] else None, "aligned": False})
        feats.append(g._feature(p, coords, kind == "street"))
    return {"type": "FeatureCollection", "features": feats}


def drawn_as(cell):
    """Street pieces whose names were swapped (sketch_set2 name swaps): piece
    key -> the key whose line it is drawn on. The route mark stays on the
    drawn line, so route membership and order follow the line, not the name."""
    out = {}
    for a, b in cell.get("_swaps", ()):
        out[a], out[b] = b, a
    return out


def sketch_feature_collection(tpl, cell):
    ids, seq = base_ids(tpl), route_sequence(tpl)
    feats, align = [], {}
    drawn = drawn_as(cell)
    for sid, (k, coords, kind) in enumerate(_items(cell)):
        p, order = _props(kind, tpl, drawn.get(k, k), seq)
        p.update({"id": sid, "sid": f"S{sid}", "SketchRouteSeqOrder": order, "aligned": True})
        feats.append(g._feature(p, coords, kind == "street"))
        align[str(len(align) + 1)] = {"BaseAlign": {"0": [ids[k]]}, "SketchAlign": {"0": [f"S{sid}"]},
                                      "genType": "No generalization", "degreeOfGeneralization": 0.0}
    align["checkAlignnum"] = len(align)
    return {"type": "FeatureCollection", "features": feats}, align


# ---------------------------------------------------------------------------
# RENDERING (hand-drawn style; adapted from the discriminator generator)
# ---------------------------------------------------------------------------
PLAIN_FONTS = ["PatrickHand-Regular.ttf", "Kalam-Regular.ttf", "ArchitectsDaughter-Regular.ttf"]


def _rounded(pts, keep=(), closed=False, radius=12.0):
    """Round the corners of a line or ring as a hand would (render only):
    each corner becomes a short curve starting up to `radius` before it.
    Vertices in `keep` (junctions) stay sharp so streets still meet there."""
    p = [np.array(q, float) for q in pts]
    if closed and np.allclose(p[0], p[-1]):
        p = p[:-1]
    n = len(p)
    if n < 3:
        return [tuple(q) for q in p]
    out = []
    idx = range(n) if closed else range(n)
    for i in idx:
        if not closed and i in (0, n - 1):
            out.append(p[i])
            continue
        a, b, c = p[i - 1], p[i], p[(i + 1) % n]
        if tuple(map(float, b)) in keep:
            out.append(b)
            continue
        la, lc = np.linalg.norm(b - a), np.linalg.norm(c - b)
        r = min(radius, 0.4 * la, 0.4 * lc)
        if r < 0.5:
            out.append(b)
            continue
        s0, s1 = b + (a - b) / la * r, b + (c - b) / lc * r
        for t in np.linspace(0, 1, 7):
            out.append((1 - t) ** 2 * s0 + 2 * (1 - t) * t * b + t ** 2 * s1)
    if closed:
        out.append(out[0])
    return [tuple(map(float, q)) for q in out]


def _is_river(ring):
    """Long and narrow water (a river) rather than a lake."""
    from shapely.geometry import Polygon as _P
    P = _P(ring)
    width = 2 * P.area / max(P.exterior.length, 1e-9)
    x0, y0, x1, y1 = P.bounds
    return math.hypot(x1 - x0, y1 - y0) > 5 * width


def _halo(txt):
    import matplotlib.patheffects as pe
    txt.set_path_effects([pe.withStroke(linewidth=3.0, foreground="white")])
    return txt


def render(tpl, cell, path, seed=0, clean=False, plain=False):
    """plain (sketch set v2): one ink only, no fills, no route marking and
    a steadier hand (less wobble), as on real paper sketch maps."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    U2PT = g.U2PT
    rng = np.random.default_rng(seed)
    if clean:
        fp = fm.FontProperties(family="DejaVu Sans")
        fscale, ink, pen, road_w, amp = 0.8, "#6b6b6b", 1.0, 16.0, 0.0
        bg, road_fill, bld_fill, bld_edge = "#f4f1ea", "#ffffff", "#e3d3b8", "#8a7556"
        text_col, park_fill, park_edge = "#333333", "#c8e0b0", "#6f9a4c"
    else:
        fname = g.FONT_FILES[int(rng.integers(len(g.FONT_FILES)))]
        fp = fm.FontProperties(fname=os.path.join(g.FONTS_DIR, fname))
        fscale = g.FONT_SCALE[fname]
        ink = g.INKS[int(rng.integers(len(g.INKS)))]
        pen = float(rng.uniform(1.25, 1.7))
        road_w = float(rng.uniform(15.5, 17.5))
        amp = float(rng.uniform(1.4, 2.3))
        bg, road_fill, bld_fill, bld_edge = "white", "white", "white", ink
        text_col, park_fill, park_edge = ink, "#d7e4c7", "#4e7030"
        if plain:
            fname = PLAIN_FONTS[int(rng.integers(len(PLAIN_FONTS)))]
            fp = fm.FontProperties(fname=os.path.join(g.FONTS_DIR, fname))
            fscale = g.FONT_SCALE[fname]
            amp = float(rng.uniform(0.5, 0.9))
            pen = float(rng.uniform(1.1, 1.5))
            park_fill, park_edge = "white", ink
    fig, ax = g.new_axes(bg)

    if plain:
        junctions = {tuple(map(float, c[0])) for c in cell["streets"].values()} | \
                    {tuple(map(float, c[-1])) for c in cell["streets"].values()}
        cell = {"streets": {k: _rounded(c, keep=junctions) for k, c in cell["streets"].items()},
                "landmarks": {k: _rounded(r, closed=True, radius=2.5)[:-1] for k, r in cell["landmarks"].items()},
                "parks": {k: _rounded(r, closed=True, radius=14.0)[:-1] for k, r in cell["parks"].items()},
                "water": {k: _rounded(r, closed=True, radius=14.0)[:-1] for k, r in cell.get("water", {}).items()}}
    for k, ring in cell["parks"].items():
        pl = g.wobble(g.densify(ring, closed=True), rng, amp * 0.8, closed=True)
        ax.fill(pl[:, 0], pl[:, 1], facecolor=park_fill, edgecolor=park_edge,
                lw=pen * U2PT, joinstyle="round", zorder=1)
        px = sum(p[0] for p in ring) / len(ring)
        py = max(p[1] for p in ring) - 16
        t_ = ax.text(px, py, tpl["park_names"].get(k, k), fontproperties=fp, fontsize=(10 if plain else 9) * fscale,
                     ha="center", va="center", color=ink if plain else "#355722", zorder=6)
        if plain:
            _halo(t_)

    for k, ring in cell.get("water", {}).items():
        pl = g.wobble(g.densify(ring, closed=True), rng, amp * 0.8, closed=True)
        if plain and _is_river(ring):          # a river: banks with a mild wave
            dp = g.densify(ring, step=2.0, closed=True)
            sd = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dp, axis=0), axis=1))])
            tg = np.gradient(dp, axis=0)
            tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
            pl = dp + np.column_stack([-tg[:, 1], tg[:, 0]]) * (0.9 * np.sin(2 * math.pi * sd / 28.0))[:, None]
        # (a lake is drawn like a park: a smooth freehand outline)
        ax.fill(pl[:, 0], pl[:, 1], facecolor="#aad3df" if clean else ("white" if plain else "#dbe9f2"),
                edgecolor=ink if plain else "#5b8fb0", lw=pen * U2PT, joinstyle="round", zorder=1)

    streets = cell["streets"]
    ends = g.dead_ends(streets)
    lines, caps, by_key = [], [], {}
    for k, coords in streets.items():
        line = g.wobble(g.densify(coords), rng, amp)
        lines.append(line)
        d0, d1 = g.end_dirs(line)
        if ends[(k, 0)]:
            caps.append((line[0], d0))
        if ends[(k, -1)]:
            caps.append((line[-1], d1))
        by_key[k] = line
    g.draw_roads(ax, lines, caps, road_w, pen, ink, road_fill, bg)

    import matplotlib.pyplot as plt  # noqa: F811
    for k in [k for k in by_key if is_route(tpl, k) and not plain]:
        line = by_key[k]
        seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        for f in (0.25, 0.75):
            i = min(int(np.searchsorted(s, f * s[-1])), len(line) - 2)
            p, d = line[i], line[i + 1] - line[i]
            d = d / max(np.linalg.norm(d), 1e-9)
            n = np.array([-d[1], d[0]])
            ax.add_patch(plt.Polygon([p + d * 5, p - d * 4 + n * 4, p - d * 4 - n * 4],
                                     closed=True, color="#c0392b", zorder=3))

    if plain:
        _plain_labels(ax, tpl, cell, by_key, fp, fscale, road_w, pen, text_col, bld_fill, bld_edge, rng, amp)
    else:
        labelled = set()
        for k, line in sorted(by_key.items(), key=lambda kv: -len(kv[1])):
            name = tpl["street_names"].get(_base_key(k), k)
            if name in labelled or len(line) < 6:
                continue
            labelled.add(name)
            p, ang = g._mid_and_angle(line)
            ax.text(p[0], p[1], name, fontproperties=fp,
                    fontsize=(road_w - 2 * pen) * U2PT * 0.78 * fscale,
                    rotation=ang, rotation_mode="anchor", ha="center", va="center",
                    color=text_col, zorder=4)

        for k, ring in cell["landmarks"].items():
            r = g.wobble(g.densify(ring, closed=True), rng, amp * 0.8, closed=True)
            ax.fill(r[:, 0], r[:, 1], facecolor=bld_fill, edgecolor=bld_edge,
                    lw=pen * U2PT, joinstyle="round", zorder=5)
            cx, cy = _centroid(ring)
            ax.text(cx, cy, tpl["landmark_names"].get(k, k), fontproperties=fp,
                    fontsize=7.5 * fscale, ha="center", va="center", color=text_col, zorder=6)
    fig.savefig(path, dpi=g.DPI, facecolor=bg)
    plt.close(fig)


def _text_box(x, y, w, h, ang=0.0):
    """Footprint (map units) of a text of width w, height h centred at x, y."""
    from shapely.geometry import Polygon as _P
    from shapely import affinity as _af
    return _af.rotate(_P([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2),
                          (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)]), ang, origin=(x, y))


def _plain_labels(ax, tpl, cell, by_key, fp, fscale, road_w, pen, ink, bld_fill, bld_edge, rng, amp):
    """Labels that do not run over buildings or each other: a landmark's name
    inside its box when it fits, else beside it; a street name where it
    crosses no building, else left out; water named."""
    from shapely.geometry import LineString as _L, Polygon as _P
    from shapely.ops import unary_union as _U
    U2PT = g.U2PT
    char = 0.44 / U2PT                       # text width per point of font size, in map units
    boxes = {k: _P(r) for k, r in cell["landmarks"].items()}
    roads = _U([_L(c).buffer(road_w / 2) for c in by_key.values()])
    # park titles (drawn by the caller near the top) and park outlines are obstacles too
    taken = []
    for pk, ring in cell["parks"].items():
        px = sum(q[0] for q in ring) / len(ring)
        py = max(q[1] for q in ring) - 16
        nm = tpl["park_names"].get(pk, pk)
        taken.append(_text_box(px, py, len(nm) * 9 * fscale * 0.44 / U2PT, 9 * fscale * 1.25 / U2PT))
    outlines = _U([_P(r).exterior.buffer(1.5) for r in list(cell["parks"].values())
                   + list(cell.get("water", {}).values())]) if (cell["parks"] or cell.get("water")) else None
    fs_lm = 8.5 * fscale
    for k, ring in cell["landmarks"].items():
        r = g.wobble(g.densify(ring, closed=True), rng, amp * 0.8, closed=True)
        ax.fill(r[:, 0], r[:, 1], facecolor=bld_fill, edgecolor=bld_edge,
                lw=pen * U2PT, joinstyle="round", zorder=5)
    for k, ring in cell["landmarks"].items():
        name = tpl["landmark_names"].get(k, k)
        P = boxes[k]
        x0, y0, x1, y1 = P.bounds
        cx, cy = P.centroid.x, P.centroid.y
        tw, th = len(name) * fs_lm * char, fs_lm * 1.25 / U2PT
        inside = _text_box(cx, cy, tw, th)
        if P.buffer(1.0).contains(inside):
            _halo(ax.text(cx, cy, name, fontproperties=fp, fontsize=fs_lm, ha="center", va="center",
                          color=ink, zorder=6))
            taken.append(inside)
            continue
        others = _U([b for o, b in boxes.items() if o != k] + taken) if (len(boxes) > 1 or taken) else None
        best = None
        for dx, dy in ((x1 - cx + 3 + tw / 2, 0), (x0 - cx - 3 - tw / 2, 0),
                       (0, y1 - cy + 3 + th / 2), (0, y0 - cy - 3 - th / 2)):
            cand = _text_box(cx + dx, cy + dy, tw, th)
            score = (cand.intersection(roads).area + 5 * (cand.intersection(others).area if others else 0)
                     + 3 * (cand.intersection(outlines).area if outlines is not None else 0))
            if best is None or score < best[0]:
                best = (score, cx + dx, cy + dy, cand)
        _, tx, ty, cand = best
        _halo(ax.text(tx, ty, name, fontproperties=fp, fontsize=fs_lm, ha="center", va="center",
                      color=ink, zorder=6))
        taken.append(cand)
    # street names: on the longest piece, at the first spot that crosses no building
    blocked = _U(list(boxes.values()) + taken)
    labelled = set()
    fs_st = min(8.0, (road_w - 2 * pen) * U2PT * 0.8) * fscale
    for k, line in sorted(by_key.items(), key=lambda kv: -len(kv[1])):
        name = tpl["street_names"].get(_base_key(k), k)
        if name in labelled or len(line) < 6:
            continue
        L = _L(line)
        tw, th = len(name) * fs_st * char, fs_st * 1.1 / U2PT
        if tw > 0.9 * L.length:
            continue
        for f in (0.5, 0.35, 0.65, 0.22, 0.78):
            q = L.interpolate(f, normalized=True)
            a_ = L.interpolate(max(0, L.project(q) - 6))
            b_ = L.interpolate(min(L.length, L.project(q) + 6))
            ang = math.degrees(math.atan2(b_.y - a_.y, b_.x - a_.x))
            ang = ang - 180 if ang > 90 else (ang + 180 if ang <= -90 else ang)
            cand = _text_box(q.x, q.y, tw, th, ang)
            if not cand.intersects(blocked):
                _halo(ax.text(q.x, q.y, name, fontproperties=fp, fontsize=fs_st, rotation=ang,
                              rotation_mode="anchor", ha="center", va="center", color=ink, zorder=4))
                labelled.add(name)
                blocked = blocked.union(cand)
                break
    for k, ring in cell.get("water", {}).items():
        c = _P(ring).representative_point()
        _halo(ax.text(c.x, c.y, tpl.get("water_names", {}).get(k, k), fontproperties=fp,
                      fontsize=10 * fscale, ha="center", va="center", color=ink, zorder=6))


# ---------------------------------------------------------------------------
# DESIGN TABLE (levels 0-3, 96 sketch maps per base map)
# ---------------------------------------------------------------------------
QA_TYPES = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
GMDA_TYPES = ["G1", "G2", "G3", "G4", "G5", "G6"]
QA_OF = {"Q1": {"LeftRight"}, "Q2": {"Connectedness", "OPRA"}, "Q3": {"RCC"},
         "Q4": {"DE9IM"}, "Q5": {"OPRA"}, "Q6": {"LinearOrdering"}}
LANDMARK_GMDA = {"G1", "G2", "G3", "G4", "G6"}     # edits that move a bounding box
JUNCTION_GMDA = {"G1", "G2", "G3", "G5"}           # edits that move a junction
# (code, slot, strength) of each GMDA type at level 1 and level 2
LEVEL1 = {"G1": [("G1", 0, 20)], "G2": [("G2", 0, 0.85)], "G3": [("G3", 0, 0.05)],
          "G4": [("G4", 0, None)], "G5": [("G5", 0, None)], "G6": [("G6", 0, ("rotate", 15))]}
LEVEL2 = {"G1": [[("G1", 0, 40)], [("G1", 0, 180)]], "G2": [[("G2", 0, 0.7)]],
          "G3": [[("G3", 0, 0.1)]], "G4": [[("G4", 0, None), ("G4", 1, None)]],
          "G5": [[("G5", 0, None), ("G5", 1, None)]],
          "G6": [[("G6", 0, ("scale", 0.8)), ("G6", 1, ("shear", 0.4))]]}


def _label(edits):
    parts = []
    for code, slot, strength in edits:
        s = code
        if code in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "G4", "G5", "N4") and slot:
            s += f"s{slot + 1}"
        if strength is not None:
            s += "-" + ("".join(map(str, strength)) if isinstance(strength, tuple) else str(strength))
        parts.append(s)
    return "+".join(parts)


def design_table(tpl):
    """[(name, level, edits)] for one base map, in a fixed order."""
    rows = []
    for code in ("N0", "N1", "N2", "N3"):
        rows.append(("0", [(code, 0, None)]))
    rows.append(("0", [("N4", 0, None)]))
    for q in QA_TYPES:
        rows.append(("1", [(q, 0, None)]))
    for gm in GMDA_TYPES:
        rows.append(("1", LEVEL1[gm]))
    for q in QA_TYPES:
        rows.append(("2", [(q, 0, None), (q, 1, None)]))
    for gm in GMDA_TYPES:
        for edits in LEVEL2[gm]:
            rows.append(("2", edits))
    for i, a in enumerate(QA_TYPES):
        for b in QA_TYPES[i + 1:]:
            rows.append(("3a", [(a, 0, None), (b, 0, None)]))
    for i, a in enumerate(GMDA_TYPES):
        for b in GMDA_TYPES[i + 1:]:
            rows.append(("3b", LEVEL1[a] + LEVEL1[b]))
    for q in QA_TYPES:
        for gm in GMDA_TYPES:
            rows.append(("3c", [(q, 0, None)] + LEVEL1[gm]))
    return [(f"{tpl['name']}_L{lvl}_{_label(edits)}", lvl, edits) for lvl, edits in rows]


def expected(edits):
    codes = {code for code, _, _ in edits}
    qa = set().union(*[QA_OF.get(c, set()) for c in codes])
    land = bool(codes & LANDMARK_GMDA)
    junc = bool(codes & JUNCTION_GMDA)
    gm = land or junc
    cls = {(False, False): "none", (True, False): "QA", (False, True): "GMDA",
           (True, True): "both"}[(bool(qa), gm)]
    return cls, qa, land, junc


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def write_set(tpl, out):
    import csv, json
    os.makedirs(out, exist_ok=True)
    base = build(tpl, [("N0", 0, None)], schematized=False)
    render(tpl, base, os.path.join(out, "basemap.png"), clean=True)
    with open(os.path.join(out, "basemap.png.geojson"), "w", encoding="utf-8") as fh:
        json.dump(base_feature_collection(tpl), fh)
    alignment, rows = {}, []
    for i, (name, level, edits) in enumerate(design_table(tpl)):
        cell = build(tpl, edits)
        render(tpl, cell, os.path.join(out, name + ".png"), seed=1000 + i)
        fc, al = sketch_feature_collection(tpl, cell)
        with open(os.path.join(out, name + ".png.geojson"), "w", encoding="utf-8") as fh:
            json.dump(fc, fh)
        alignment[name + ".png"] = al
        cls, qa, land, junc = expected(edits)
        rows.append({"sketch": name, "base": tpl["name"], "level": level,
                     "edits": _label(edits), "class": cls,
                     "expected_QA": " ".join(sorted(qa)),
                     "expected_landmark_GMDA": "changes" if land else "same",
                     "expected_junction_GMDA": "changes" if junc else "same"})
    with open(os.path.join(out, "alignment.json"), "w", encoding="utf-8") as fh:
        json.dump(alignment, fh)
    with open(os.path.join(out, "answer_key.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "sketch_set")
    names = sys.argv[2:] or list(TEMPLATES)
    for n in names:
        rows = write_set(TEMPLATES[n], os.path.join(root, n))
        print(f"base map {n}: {len(rows)} sketch maps -> {os.path.join(root, n)}")
