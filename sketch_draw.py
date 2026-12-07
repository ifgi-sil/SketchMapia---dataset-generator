"""Hand-drawn rendering of a sketch map, after real sketch maps (pen or
pencil on paper). Only the picture: the analysis reads the GeoJSON.

Each sketch gets an "author" (from its seed) who decides how it is drawn:
  * ink: black / blue-black pen or grey pencil, one colour, no fills;
  * streets as double lines whose outlines open where streets meet (the
    outline of all roads together), dead ends left open, width by street
    class with the author's own hand (wider main roads, uneven width);
  * street names written between the lines for some streets;
  * landmarks as small boxes with the name inside or beside, a few only as
    a word, churches with a cross, castles / town halls with a roof;
  * parks as a freehand outline, hatched by some authors;
  * water as wavy lines (river banks, lake shore) with a few ripples;
  * no route marking (the route is not drawn on a sketch map).
"""
import math
import os

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

import make_discriminator_sketchmaps as g

W, H = g.W, g.H
ROAD_W = {"main": 19.0, "minor": 14.0, "lane": 10.0}
CHURCH = ("church", "chapel", "temple", "kirche", "cathedral", "dom")
ROOFED = ("castle", "burg", "town hall", "rathaus", "schloss", "museum", "station")
PENCIL = ["#4a4a4a", "#5a5a5a", "#3c3c3c"]
PEN = ["#151515", "#1d2433", "#222222", "#1a2747"]


def author(seed):
    r = np.random.default_rng(seed)
    pencil = r.random() < 0.5
    font = g.FONT_FILES[int(r.integers(len(g.FONT_FILES)))]
    return {
        "rng": r,
        "ink": (PENCIL if pencil else PEN)[int(r.integers(3 if pencil else 4))],
        "alpha": float(r.uniform(0.75, 0.95)) if pencil else 1.0,
        "pen": float(r.uniform(0.7, 1.0)) if pencil else float(r.uniform(1.0, 1.5)),
        "road": float(r.uniform(0.85, 1.15)),
        "amp": float(r.uniform(0.8, 2.0)),
        "font": font, "fscale": g.FONT_SCALE[font],
        "label_streets": float(r.uniform(0.2, 0.8)),
        "label_only": float(r.uniform(0.0, 0.25)),
        "hatch_parks": r.random() < 0.4,
        "pictograms": r.random() < 0.6,
    }


def _plot(ax, pts, a, lw=1.0, z=3):
    p = np.asarray(pts, float)
    ax.plot(p[:, 0], p[:, 1], color=a["ink"], alpha=a["alpha"],
            lw=a["pen"] * lw * float(a["rng"].uniform(0.85, 1.15)),
            solid_capstyle="round", solid_joinstyle="round", zorder=z)


def _stroke(ax, coords, a, closed=False, amp=None, lw=1.0, z=3):
    pts = g.wobble(g.densify(coords, step=4.0, closed=closed), a["rng"], a["amp"] if amp is None else amp,
                   closed=closed)
    _plot(ax, pts, a, lw, z)


def _wavy(coords, a, amp=1.6, lam=9.0, closed=False):
    """A line drawn as a wave (water)."""
    p = g.densify(coords, step=1.5, closed=closed)
    if len(p) < 3:
        return p
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    ph = float(a["rng"].uniform(0, 6.28))
    return p + n * (amp * np.sin(2 * math.pi * s / lam + ph))[:, None]


def _lines(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom]
    return [x for x in getattr(geom, "geoms", []) if x.geom_type == "LineString" and x.length > 1.5]


def _text(ax, a, x, y, s, size, rot=0.0, z=6, ha="center"):
    from matplotlib import font_manager as fm
    fp = fm.FontProperties(fname=os.path.join(g.FONTS_DIR, a["font"]))
    ax.text(x, y, s, fontproperties=fp, fontsize=size * a["fscale"], rotation=rot,
            rotation_mode="anchor", ha=ha, va="center", color=a["ink"], alpha=a["alpha"], zorder=z)


def _roads(ax, tpl, cell, a):
    classes = tpl.get("street_classes", {})
    widths, geoms = {}, {}
    for k, c in cell["streets"].items():
        base = k.split("#", 1)[0]
        w = ROAD_W[classes.get(base, "minor")] * a["road"] * float(a["rng"].uniform(0.92, 1.08))
        widths[k], geoms[k] = w, LineString(c)
    # round caps: pieces meeting at a junction leave no notches in the outline
    area = unary_union([geoms[k].buffer(widths[k] / 2, cap_style=1, join_style=1) for k in geoms])
    outline = area.boundary
    # open the dead ends: drop the short cap across each free street end
    ends = {}
    for k, c in cell["streets"].items():
        for p in (tuple(c[0]), tuple(c[-1])):
            ends.setdefault(p, []).append(k)
    for p, ks in ends.items():
        if len(ks) == 1 and not any(geoms[o].distance(Point(p)) < 1e-6 for o in geoms if o != ks[0]):
            outline = outline.difference(Point(p).buffer(widths[ks[0]] / 2 + 1.0))
    for ln in _lines(outline):
        _stroke(ax, list(ln.coords), a, closed=ln.is_ring, amp=a["amp"] * 0.8)
    return geoms, widths


def _street_names(ax, tpl, geoms, widths, a):
    names = tpl.get("street_names", {})
    by_name = {}
    for k, gm in geoms.items():
        nm = names.get(k.split("#", 1)[0], None)
        if nm and gm.length > 80:
            by_name.setdefault(nm, []).append((gm.length, k))
    for nm, items in by_name.items():
        if a["rng"].random() > a["label_streets"]:
            continue
        _, k = max(items)
        gm = geoms[k]
        p = gm.interpolate(0.5, normalized=True)
        q = gm.interpolate(min(gm.length, gm.project(p) + 6))
        o = gm.interpolate(max(0, gm.project(p) - 6))
        ang = math.degrees(math.atan2(q.y - o.y, q.x - o.x))
        ang = ang - 180 if ang > 90 else (ang + 180 if ang < -90 else ang)
        _text(ax, a, p.x, p.y, nm, widths[k] * g.U2PT * 0.62, rot=ang)


def _hatch(ax, poly, a, step=9.0, ang=45.0):
    x0, y0, x1, y1 = poly.bounds
    d = math.hypot(x1 - x0, y1 - y0)
    c = poly.centroid
    v = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    n = np.array([-v[1], v[0]])
    for t in np.arange(-d / 2, d / 2, step):
        base = np.array([c.x, c.y]) + n * t
        seg = LineString([tuple(base - v * d), tuple(base + v * d)]).intersection(poly.buffer(-2))
        for ln in _lines(seg):
            _stroke(ax, list(ln.coords), a, amp=0.3, lw=0.6, z=1.5)


def _parks(ax, tpl, cell, a):
    for k, ring in cell["parks"].items():
        _stroke(ax, ring, a, closed=True, amp=a["amp"] * 1.4, z=2)
        P = Polygon(ring)
        if a["hatch_parks"]:
            _hatch(ax, P, a, ang=float(a["rng"].uniform(25, 65)))
        x0, y0, x1, y1 = P.bounds
        cx = P.centroid.x
        cut = LineString([(cx, y0 - 1), (cx, y1 + 1)]).intersection(P)
        top = max((max(c[1] for c in ln.coords) for ln in _lines(cut)), default=None)
        lab = Point(cx, top - 13) if top is not None else P.representative_point()
        if not P.contains(lab):
            lab = P.representative_point()
        _text(ax, a, lab.x, lab.y, tpl.get("park_names", {}).get(k, k), 9)


def _water(ax, tpl, cell, a):
    for k, ring in cell.get("water", {}).items():
        P = Polygon(ring)
        # a river is drawn as its two banks, open at the ends; a lake as its shore
        width = 2 * P.area / P.exterior.length
        hull = list(P.convex_hull.exterior.coords)
        e1, e2 = max(((p, q) for p in hull for q in hull), key=lambda pq: math.dist(*pq))
        shore = P.exterior
        if math.dist(e1, e2) > 4 * width:
            shore = shore.difference(unary_union([Point(e1).buffer(width * 0.75), Point(e2).buffer(width * 0.75)]))
        for ln in _lines(shore):
            ax.plot(*_wavy(list(ln.coords), a, closed=ln.is_ring).T, color=a["ink"], alpha=a["alpha"],
                    lw=a["pen"] * 0.9, zorder=1.8)
        # ripples inside
        x0, y0, x1, y1 = P.bounds
        for _ in range(int(min(6, P.area / 1500)) + 1):
            for _try in range(20):
                x, y = a["rng"].uniform(x0, x1), a["rng"].uniform(y0, y1)
                rip = LineString([(x - 7, y), (x + 7, y)])
                if P.buffer(-3).contains(rip):
                    ax.plot(*_wavy(list(rip.coords), a, amp=1.2, lam=6).T, color=a["ink"],
                            alpha=a["alpha"], lw=a["pen"] * 0.6, zorder=1.8)
                    break
        c = P.representative_point()
        _text(ax, a, c.x, c.y, tpl.get("water_names", {}).get(k, k), 8.5, z=6)


def _landmarks(ax, tpl, cell, a):
    names = tpl.get("landmark_names", {})
    for k, ring in cell["landmarks"].items():
        nm = names.get(k, k)
        P = Polygon(ring)
        c = P.centroid
        low = nm.lower()
        if P.area < 900 and a["rng"].random() < a["label_only"]:
            _text(ax, a, c.x, c.y, nm, 7.5)          # only a word where it is
            continue
        _stroke(ax, ring, a, closed=True, amp=a["amp"] * 0.5, z=4)
        x0, y0, x1, y1 = P.bounds
        if a["pictograms"] and any(s in low for s in CHURCH):
            cx, top = x0 + 6, y1 + 2
            _stroke(ax, [(cx, top), (cx, top + 10)], a, amp=0.2, z=4)
            _stroke(ax, [(cx - 3.5, top + 6.5), (cx + 3.5, top + 6.5)], a, amp=0.2, z=4)
        elif a["pictograms"] and any(s in low for s in ROOFED):
            _stroke(ax, [(x0, y1), ((x0 + x1) / 2, y1 + min(10, (x1 - x0) * 0.35)), (x1, y1)], a, amp=0.3, z=4)
        size = 7.0 if len(nm) * 4.2 < (x1 - x0) else 6.2
        if len(nm) * 3.6 < (x1 - x0):
            _text(ax, a, c.x, c.y, nm, size)
        else:                                          # name beside the box
            _text(ax, a, x1 + 3, c.y, nm, 6.5, ha="left")


def render_sketch(tpl, cell, path, seed=0):
    import matplotlib.pyplot as plt
    a = author(seed)
    fig, ax = g.new_axes("white")
    _water(ax, tpl, cell, a)
    _parks(ax, tpl, cell, a)
    geoms, widths = _roads(ax, tpl, cell, a)
    _street_names(ax, tpl, geoms, widths, a)
    _landmarks(ax, tpl, cell, a)
    fig.savefig(path, dpi=g.DPI, facecolor="white")
    plt.close(fig)
