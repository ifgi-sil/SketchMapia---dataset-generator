"""Base map previews for the sketch map set: two candidate designs.

  A  one layout style per size
       A_S  planned grid with a diagonal main road   (like Puducherry)
       A_M  winding hill town with a lake            (like Ooty)
       A_L  organic core, ring road, grid suburb,
            river and railway                        (like Muenster)
  B  one mixed style at three sizes (procedural: uneven, slightly rotated
     grid with jittered junctions, a diagonal main road, a curved street,
     dead-end lanes; river from M, railway in L)

Only previews: geometry + a rendering in a map-like style + statistics
(junctions, landmarks, related pairs per QA measure). Nothing here feeds
the sketch set yet.

    python base_preview.py            -> scripts/base_preview/*.png
"""
import math
import os
import random
import sys

import networkx as nx
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "base_preview")
W, H = 850.0, 600.0
ROAD_W = {"main": 15.0, "minor": 10.0, "lane": 7.0}


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def smooth(pts, n=10, closed=False):
    """Catmull-Rom spline through all points (passes through each one).
    closed: the points form a loop (first point not repeated)."""
    pts = [np.array(p, float) for p in pts]
    if len(pts) < 3:
        return [tuple(p) for p in pts]
    if closed:
        ext = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        ext = [2 * pts[0] - pts[1]] + pts + [2 * pts[-1] - pts[-2]]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(pts[0] if closed else pts[-1])
    return [tuple(map(float, p)) for p in out]


def frame(line, t):
    """Point, unit tangent and left normal at fraction t of a line."""
    L = line.length
    a = line.interpolate(max(0.0, t * L - 2.0))
    b = line.interpolate(min(L, t * L + 2.0))
    p = line.interpolate(t * L)
    d = np.array([b.x - a.x, b.y - a.y])
    d /= max(np.linalg.norm(d), 1e-9)
    return np.array([p.x, p.y]), d, np.array([-d[1], d[0]])


SHAPES = {
    # local unit outlines: x along the street (-.5..5), y away from it (0..1)
    "rect": [(-.5, 0), (.5, 0), (.5, 1), (-.5, 1)],
    "L": [(-.5, 0), (.5, 0), (.5, .45), (0, .45), (0, 1), (-.5, 1)],
    "T": [(-.5, 0), (.5, 0), (.5, .4), (.18, .4), (.18, 1), (-.18, 1), (-.18, .4), (-.5, .4)],
    "notch": [(-.5, 0), (.5, 0), (.5, 1), (.15, 1), (.15, .75), (-.15, .75), (-.15, 1), (-.5, 1)],
    "chamfer": [(-.5, 0), (.5, 0), (.5, .7), (.25, 1), (-.5, 1)],
}


def corner_touch(p, d, n, side, w, depth, lift=3.0):
    """Small building touching the street centreline with ONE vertex (p).
    An edge lying on the line is classified unreliably by the DE9IM
    qualifier (touch on one map, 'unknown' on the other after rounding);
    a single shared vertex is stable."""
    pts = [p,
           p + d * (w / 2) + n * side * lift,
           p + d * (w / 2) + n * side * (lift + depth),
           p - d * (w / 2) + n * side * (lift + depth),
           p - d * (w / 2) + n * side * lift]
    return Polygon([(float(q[0]), float(q[1])) for q in pts])


def oriented(p, d, n, side, w, depth, offset, shape="rect"):
    """Building of width w along the street and given depth, its street
    side at distance `offset` from the centreline on side +1 (left) / -1."""
    pts = []
    for u, v in SHAPES[shape]:
        q = p + d * (u * w) + n * side * (offset + v * depth)
        pts.append((float(q[0]), float(q[1])))
    return Polygon(pts)


# ---------------------------------------------------------------------------
# map model
# ---------------------------------------------------------------------------
class Map:
    def __init__(self, name, title, seed=1):
        self.name, self.title = name, title
        self.streets = {}      # name -> (LineString, class)
        self.buildings = {}    # name -> Polygon
        self.parks = {}        # name -> Polygon
        self.water = {}        # name -> Polygon
        self.rail = {}         # name -> LineString
        self.route = []        # street names, in order (whole streets)
        self.route_pts = None  # optional (from, to) points for a path search
        self.rng = random.Random(seed)

    # streets ---------------------------------------------------------------
    def street(self, name, pts, cls="minor", curved=False, closed=False):
        pts = [self._resolve(p) for p in pts]
        coords = smooth(pts, closed=closed) if curved else pts
        self.streets[name] = (LineString(coords), cls)

    def _resolve(self, p):
        """('on', street, (x, y)): the point of that street nearest (x, y),
        so a street can end exactly on another (T-junction)."""
        if isinstance(p, tuple) and len(p) == 3 and p[0] == "on":
            line = self.streets[p[1]][0]
            q = line.interpolate(line.project(Point(p[2])))
            return (q.x, q.y)
        return tuple(map(float, p))

    def rotate(self, deg, origin=(W / 2, H / 2)):
        rot = lambda g: affinity.rotate(g, deg, origin=origin)
        self.streets = {k: (rot(g), c) for k, (g, c) in self.streets.items()}
        for d in (self.buildings, self.parks, self.water, self.rail):
            for k in d:
                d[k] = rot(d[k])
        if self.route_pts:
            self.route_pts = tuple(tuple(rot(Point(q)).coords[0]) for q in self.route_pts)

    def clip(self, margin=6.0):
        box = Polygon([(margin, margin), (W - margin, margin), (W - margin, H - margin), (margin, H - margin)])
        out = {}
        for k, (g, c) in self.streets.items():
            g = g.intersection(box)
            if g.is_empty:
                continue
            g = max(getattr(g, "geoms", [g]), key=lambda x: x.length)
            if g.length > 20:
                out[k] = (g, c)
        self.streets = out

    # derived ---------------------------------------------------------------
    def lines(self):
        return [g for g, _ in self.streets.values()]

    def road_area(self, extra=0.0, cap_style=2):
        return unary_union([g.buffer(ROAD_W[c] / 2 + extra, cap_style=cap_style)
                            for g, c in self.streets.values()])

    def blocks(self):
        return [p for p in polygonize(unary_union(self.lines())) if p.area > 400]

    def block_at(self, xy):
        for b in self.blocks():
            if b.contains(Point(xy)):
                return b
        raise ValueError(f"{self.name}: no block at {xy}")

    def park_block(self, name, xy, inset=14.0, cut=None, max_area=18000.0):
        """A park in the block at xy, kept clear of every street (dead-end
        lanes too). A large block gets a smaller park of the same shape."""
        b = self.block_at(xy).buffer(-inset, join_style=2)
        if b.area > max_area:
            f = math.sqrt(max_area / b.area)
            b = affinity.scale(b, f, f, origin=b.centroid)
        b = b.difference(self.road_area(extra=inset - 4, cap_style=1))   # round ends: no contact at a dead end
        if cut is not None:
            b = b.difference(cut)
        if b.is_empty:
            return
        if b.geom_type != "Polygon":
            b = max(b.geoms, key=lambda g: g.area)
        if b.area < 1500:
            return
        self.parks[name] = b.simplify(1.0)

    def auto_parks(self, names, inset=12.0):
        """Parks on mid-size blocks away from the canvas edge, away from the
        parks already there; a block the water crosses keeps its dry part."""
        inner = Polygon([(40, 40), (W - 40, 40), (W - 40, H - 40), (40, H - 40)])
        water = unary_union(list(self.water.values())) if self.water else None
        taken = list(self.parks.values())
        blocks = sorted([b for b in self.blocks() if inner.contains(b.centroid)
                         and not any(b.intersects(p) for p in taken)], key=lambda b: b.area)
        dry = [b for b in blocks if water is None or not b.intersects(water)]
        wet = [b for b in blocks if b not in dry]
        mid = dry[len(dry) // 4: len(dry) // 4 + 3 * len(names)]
        self.rng.shuffle(mid)
        rest = [b for b in dry if b not in mid] + wet
        chosen = []
        for b in mid + rest:
            if len(chosen) == len(names):
                break
            if all(b.distance(o) > 30 for o in chosen + taken):
                chosen.append(b)
        for name, b in zip(names, chosen):
            pt = b.representative_point()
            self.park_block(name, (pt.x, pt.y), inset=inset,
                            cut=None if water is None else water.buffer(10))
        if len(chosen) < len(names):
            print(f"  ! {self.name}: only {len(chosen)}/{len(names)} parks")

    def river(self, name, pts, width):
        self.water[name] = LineString(smooth(pts)).buffer(width / 2, cap_style=2)

    def lake(self, name, cx, cy, rx, ry, seed=3):
        r = random.Random(seed)
        pts = []
        for k in range(14):
            a = 2 * math.pi * k / 14
            f = r.uniform(0.82, 1.12)
            pts.append((cx + rx * f * math.cos(a), cy + ry * f * math.sin(a)))
        self.water[name] = Polygon(smooth(pts + [pts[0], pts[1]], 6)[6:-6]).buffer(0)

    # buildings -------------------------------------------------------------
    def _free(self, poly, ignore=(), allow_street=None):
        if not poly.is_valid or poly.area < 50:
            return False
        if getattr(self, "_route_clear", None) is not None and poly.intersects(self._route_clear):
            return False                       # keep the route's surroundings clear
        if not Polygon([(12, 12), (W - 12, 12), (W - 12, H - 12), (12, H - 12)]).contains(poly):
            return False
        for k, (g, c) in self.streets.items():
            if k == allow_street:
                continue
            if poly.intersects(g.buffer(ROAD_W[c] / 2 + 3, cap_style=2)):
                return False
        for d in (self.water, self.parks):
            if any(poly.intersects(w.buffer(3)) for w in d.values()):
                return False
        if any(poly.intersects(b.buffer(4)) for k, b in self.buildings.items() if k not in ignore):
            return False
        return True

    def frontage(self, name, street, t, side, w, depth, gap=4.0, shape="rect"):
        """Building on the street front at about fraction t (moved along the
        street, then scaled down, until it is clear of everything)."""
        g, c = self.streets[street]
        for scale in (1.0, 0.85, 0.7):
            for dt in [0.0] + [sg * k * 0.02 for k in range(1, 12) for sg in (1, -1)]:
                tt = t + dt
                if not 0.05 < tt < 0.95:
                    continue
                p, d, n = frame(g, tt)
                poly = oriented(p, d, n, side, w * scale, depth * scale, ROAD_W[c] / 2 + gap, shape)
                if self._free(poly):
                    self.buildings[name] = poly
                    return poly
        print(f"  ! {self.name}: {name} does not fit along {street} side={side}")
        p, d, n = frame(g, t)
        self.buildings[name] = oriented(p, d, n, side, w, depth, ROAD_W[c] / 2 + gap, shape)

    def touching(self, name, street, t, side, w, depth):
        """Building whose street side lies on the street centreline (DE9IM
        touch), drawn over the road edge like a kiosk on the pavement."""
        g, _ = self.streets[street]
        p, d, n = frame(g, t)
        self.buildings[name] = corner_touch(p, d, n, side, w, depth)

    def next_to(self, name, other, w, depth=None, shape="rect"):
        """Building sharing its side wall with `other` (RCC ec), same frontage."""
        o = [np.array(q) for q in list(self.buildings[other].exterior.coords)[:-1]]
        # (front corner, other front corner, back corner on the same wall)
        for a, b, c in ((o[1], o[0], o[2]), (o[0], o[1], o[-1])):
            d = (a - b) / np.linalg.norm(a - b)
            back = c - a
            nb = back / np.linalg.norm(back)
            dep = np.linalg.norm(back) if depth is None else min(depth, np.linalg.norm(back))
            poly = Polygon([tuple(a), tuple(a + d * w), tuple(a + d * w + nb * dep), tuple(a + nb * dep)])
            if self._free(poly, ignore=(other,)):
                self.buildings[name] = poly
                return
        print(f"  ! {self.name}: {name} next to {other} collides")
        self.buildings[name] = poly

    def inside(self, name, park, w, h, dx=0.0, dy=0.0, ang=0.0, optional=False):
        """A building inside a park; optional: place it only where it fits
        (inside, clear of other buildings by 8), else leave it out."""
        c = self.parks[park].representative_point() if not (dx or dy) else self.parks[park].centroid
        x, y = c.x + dx, c.y + dy
        box = lambda x, y: affinity.rotate(Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2),
                                                    (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)]), ang)
        poly = box(x, y)
        area = self.parks[park].buffer(-3)
        x0, y0, x1, y1 = area.bounds
        clear = 8.0 if optional else 0.0
        ok = False
        for _ in range(500):
            if area.contains(poly) and not any(poly.intersects(b.buffer(clear)) for b in self.buildings.values()):
                ok = True
                break
            poly = box(self.rng.uniform(x0, x1), self.rng.uniform(y0, y1))
        if optional and not ok:
            return False
        if not area.contains(poly):
            print(f"  ! {self.name}: {name} not inside {park}")
        self.buildings[name] = poly
        return True

    def relations(self, names, walls=2, touches=2):
        """Add what makes RCC and DE9IM pairs: a building in every park,
        `walls` buildings sharing a wall with an existing one (RCC ec) and
        `touches` buildings touching a street centreline (DE9IM touch)."""
        names = iter(names)
        for park in list(self.parks):
            if not any(self.parks[park].contains(b) for b in self.buildings.values()):
                self.inside(next(names), park, 22, 16)
        # a second building in every park with room (more RCC containment pairs)
        extra = iter(["Fountain", "Playground", "Kiosk 3", "Toilets", "Ice Cream", "Shelter"])
        for park in list(self.parks):
            inner = [b for b in self.buildings.values() if self.parks[park].contains(b)]
            if len(inner) < 2:
                nm = next(extra)
                self.inside(nm, park, 18, 14, optional=True)
        hosts = [k for k, b in self.buildings.items()
                 if not any(p.contains(b) for p in self.parks.values())]
        self.rng.shuffle(hosts)
        done = 0
        for host in hosts:
            if done == walls:
                break
            o =[np.array(q) for q in list(self.buildings[host].exterior.coords)[:-1]]
            w = self.rng.uniform(16, 26)
            for a, b, c in ((o[1], o[0], o[2]), (o[0], o[1], o[-1])):
                d = (a - b) / np.linalg.norm(a - b)
                back = c - a
                if np.linalg.norm(back) < 8:
                    continue
                nb = back / np.linalg.norm(back)
                dep = np.linalg.norm(back)
                poly = Polygon([tuple(a), tuple(a + d * w), tuple(a + d * w + nb * dep), tuple(a + nb * dep)])
                if self._free(poly, ignore=(host,)):
                    self.buildings[next(names)] = poly
                    done += 1
                    break
        if done < walls:
            print(f"  ! {self.name}: only {done}/{walls} shared walls")
        keys = [k for k, (g, c) in self.streets.items() if c != "main"]
        done = 0
        for _ in range(2000):
            if done == touches:
                break
            k = self.rng.choice(keys)
            g, _ = self.streets[k]
            p, d, n = frame(g, self.rng.uniform(0.2, 0.8))
            poly = corner_touch(p, d, n, self.rng.choice((-1, 1)), 14, 14)
            if self._free(poly, allow_street=k):
                self.buildings[next(names)] = poly
                done += 1
        if done < touches:
            print(f"  ! {self.name}: only {done}/{touches} touching buildings")

    def route_landmarks(self, names, n, room=28.0, along=0.0):
        """Landmarks beside the route, spaced along it and on alternating
        sides, each with `room` of free space around it (no other building,
        park or water, no other street than the route) -- so a sketch can
        draw the route round it (Left/Right) or bend a route piece toward it
        (Linear Ordering) without touching anything else. Some sit mid-piece,
        some close to a route junction."""
        edges = self.route_path()
        route = unary_union(edges)
        others = [g for g, _ in self.streets.values() if g.intersection(route).length < 1]
        # the route as one line: where along it each near-route building lies
        chain = [tuple(c) for c in edges[0].coords]
        for e in edges[1:]:
            chain += [tuple(c) for c in e.coords][1:]
        line = LineString(chain)

        def stretch(poly):
            """(start, end) along the route and the side (+1 left / -1 right)."""
            ps = [line.project(Point(q)) for q in poly.exterior.coords]
            c = poly.centroid
            t = line.project(c)
            p0, p1 = line.interpolate(max(0, t - 1)), line.interpolate(min(line.length, t + 1))
            side = 1 if (p1.x - p0.x) * (c.y - p0.y) - (p1.y - p0.y) * (c.x - p0.x) > 0 else -1
            return min(ps), max(ps), side
        busy = [stretch(b) for b in self.buildings.values() if b.distance(route) <= 45]
        # along: free route length to keep between near-route buildings (0: none)
        cands = []
        for e in edges:
            L = e.length
            for t in sorted({0.5, 0.3, 0.7, min(0.45, 22 / L), max(0.55, 1 - 22 / L)}):
                for side in (1, -1):
                    cands.append((e, t, side))
        self.rng.shuffle(cands)
        names = [nm for nm in names if nm not in self.buildings]
        placed = []
        for e, t, side in cands:
            if len(placed) == n or not names:
                break
            mid = e.interpolate(t, normalized=True)
            cls = min(((g.distance(mid), c) for g, c in self.streets.values()))[1]
            p, d, nn = frame(e, t)
            w, dep = self.rng.uniform(20, 26), self.rng.uniform(13, 17)
            poly = oriented(p, d, nn, side, w, dep, ROAD_W[cls] / 2 + self.rng.uniform(6, 10))
            if not self._free(poly):
                continue
            halo = poly.buffer(room)
            if any(halo.intersects(b) for b in self.buildings.values()) or                any(halo.intersects(x) for x in list(self.parks.values()) + list(self.water.values())) or                any(poly.buffer(room * 0.8).intersects(g) for g in others) or                any(poly.distance(q) < room for q in placed):
                continue
            a, b, sd = stretch(poly)
            # a detour round a building pulls a SAME-side neighbour into its
            # stretch of route; the opposite side is unaffected
            if along and any(a < hi + g and b > lo - g
                             for lo, hi, s2 in busy for g in ((along,) if s2 == sd else (8.0,))):
                continue
            nm = names.pop(0)
            self.buildings[nm] = poly
            placed.append(poly)
            busy.append((a, b, sd))
        if len(placed) < n:
            print(f"  ! {self.name}: only {len(placed)}/{n} route landmarks")
        return len(placed)

    def scatter(self, names, sizes=(22, 42, 14, 26), near=None, tries=4000):
        """Frontage buildings on random streets (weighted by length)."""
        keys = [k for k in self.streets if near is None or k in near]
        weights = [self.streets[k][0].length for k in keys]
        shapes = list(SHAPES)
        placed = 0
        for _ in range(tries):
            if placed == len(names):
                break
            k = self.rng.choices(keys, weights)[0]
            g, c = self.streets[k]
            t = self.rng.uniform(0.12, 0.88)
            side = self.rng.choice((-1, 1))
            w = self.rng.uniform(sizes[0], sizes[1])
            dep = self.rng.uniform(sizes[2], sizes[3])
            shape = self.rng.choice(shapes) if w > 28 else "rect"
            p, d, n = frame(g, t)
            poly = oriented(p, d, n, side, w, dep, ROAD_W[c] / 2 + self.rng.uniform(3, 7), shape)
            if self._free(poly):
                self.buildings[names[placed]] = poly
                placed += 1
        if placed < len(names):
            print(f"  ! {self.name}: placed only {placed}/{len(names)} buildings")

    # route -----------------------------------------------------------------
    def graph(self):
        """Street network split at junctions: nodes = junctions / ends."""
        merged = unary_union(self.lines())
        G = nx.Graph()
        for seg in getattr(merged, "geoms", [merged]):
            a, b = seg.coords[0], seg.coords[-1]
            a, b = tuple(round(v, 3) for v in a), tuple(round(v, 3) for v in b)
            G.add_edge(a, b, geom=seg, w=seg.length)
        return G

    def route_path(self):
        """Edges (LineStrings) of the route, in order."""
        G = self.graph()
        if self.route_pts:
            near = lambda xy: min(G.nodes, key=lambda q: math.dist(q, xy))
            path = nx.shortest_path(G, near(self.route_pts[0]), near(self.route_pts[1]), weight="w")
            out = []
            for a, b in zip(path, path[1:]):
                g = G[a][b]["geom"]
                if tuple(round(v, 3) for v in g.coords[0]) != a:
                    g = LineString(list(g.coords)[::-1])
                out.append(g)
            return out
        return [self.streets[k][0] for k in self.route]

    # statistics ------------------------------------------------------------
    def stats(self):
        G = self.graph()
        deg = dict(G.degree())
        junctions = sum(1 for v in deg.values() if v >= 3)
        dead = sum(1 for q, v in deg.items() if v == 1
                   and 40 < q[0] < W - 40 and 40 < q[1] < H - 40)
        lines = {k: g for k, (g, _) in self.streets.items()}
        ks = list(lines)
        conn = sum(1 for i, a in enumerate(ks) for b in ks[i + 1:] if lines[a].intersects(lines[b]))
        polys = {**self.buildings, **self.parks, **self.water}
        pk = list(polys)
        rcc = sum(1 for i, a in enumerate(pk) for b in pk[i + 1:]
                  if polys[a].intersects(polys[b]))
        de9 = sum(1 for g in lines.values() for p in polys.values() if g.intersects(p))
        angles = []
        for q, v in deg.items():
            if v < 3:
                continue
            dirs = []
            for nb in G[q]:
                g = G[q][nb]["geom"]
                cs = list(g.coords)
                if tuple(round(x, 3) for x in cs[0]) != q:
                    cs = cs[::-1]
                k = min(len(cs) - 1, 3)
                dirs.append(math.degrees(math.atan2(cs[k][1] - cs[0][1], cs[k][0] - cs[0][0])))
            dirs.sort()
            gaps = [(dirs[(i + 1) % len(dirs)] - dirs[i]) % 360 for i in range(len(dirs))]
            angles.append(min(gaps))
        sharp = sum(1 for a in angles if a < 70)
        return {"streets": len(self.streets), "street pieces": G.number_of_edges(),
                "junctions": junctions, "acute (<70deg)": sharp, "dead ends": dead,
                "blocks": len(self.blocks()), "buildings": len(self.buildings),
                "parks": len(self.parks), "water": len(self.water), "rail": len(self.rail),
                "route pieces": len(self.route_path()),
                "connected street pairs": conn, "RCC related pairs": rcc,
                "DE9IM related pairs": de9}


# ---------------------------------------------------------------------------
# rendering (map-like, OpenStreetMap-ish colours)
# ---------------------------------------------------------------------------
STYLE = {"bg": "#f2efe9", "bld": "#d9d0c9", "bld_edge": "#a99c90",
         "park": "#c8facc", "park_edge": "#8fc49a", "water": "#aad3df", "water_edge": "#7fb5c6",
         "main_fill": "#fcd6a4", "main_case": "#c79d5e", "minor_fill": "#ffffff",
         "minor_case": "#b5b0a8", "lane_fill": "#ffffff", "lane_case": "#c8c3bb",
         "text": "#333333", "route": "#c0392b"}


def render(m, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    dpi = 160
    fig = plt.figure(figsize=(W * 2 / dpi, (H + 40) * 2 / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, H / (H + 40)])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), W, H, color=STYLE["bg"], zorder=0))
    u2pt = 72.0 * 2 / dpi                            # map unit -> points

    def fill(poly, fc, ec, z, lw=0.8):
        for p in getattr(poly, "geoms", [poly]):
            ax.add_patch(MPoly(np.array(p.exterior.coords), closed=True, fc=fc, ec=ec, lw=lw, zorder=z))

    for p in m.parks.values():
        fill(p, STYLE["park"], STYLE["park_edge"], 1)
    for p in m.water.values():
        fill(p, STYLE["water"], STYLE["water_edge"], 1.5)
    for g in m.rail.values():
        x, y = g.xy
        ax.plot(x, y, color="#707070", lw=4 * u2pt, zorder=2.2, solid_capstyle="butt")
        ax.plot(x, y, color="#ffffff", lw=2 * u2pt, zorder=2.3, dashes=(6, 6))

    order = ["lane", "minor", "main"]
    for i, cls in enumerate(order):                  # casings, then fills on top
        for g, c in m.streets.values():
            if c == cls:
                x, y = g.xy
                ax.plot(x, y, color=STYLE[f"{cls}_case"], lw=(ROAD_W[cls] + 2.2) * u2pt,
                        solid_capstyle="butt", solid_joinstyle="round", zorder=3 + i * 0.1)
    for i, cls in enumerate(order):
        for g, c in m.streets.values():
            if c == cls:
                x, y = g.xy
                ax.plot(x, y, color=STYLE[f"{cls}_fill"], lw=ROAD_W[cls] * u2pt,
                        solid_capstyle="butt", solid_joinstyle="round", zorder=3.5 + i * 0.1)

    for seg in m.route_path():                       # route: arrows along each piece
        L = seg.length
        for f in ((0.5,) if L < 90 else (0.3, 0.7)):
            p, d, n = frame(seg, f)
            tri = [p + d * 5, p - d * 4 + n * 4, p - d * 4 - n * 4]
            ax.add_patch(MPoly(np.array(tri), closed=True, color=STYLE["route"], zorder=6))

    for k, (g, c) in m.streets.items():              # street names on the longest straight part
        if g.length < 70:
            continue
        cs = list(g.coords)
        best = max(range(len(cs) - 1), key=lambda i: math.dist(cs[i], cs[i + 1]))
        if math.dist(cs[best], cs[best + 1]) > 0.35 * g.length or len(cs) <= 3:
            a, b = np.array(cs[best]), np.array(cs[best + 1])
            p = (a + b) / 2
        else:
            p, d, _ = frame(g, 0.5)
            a, b = p - d, p + d
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        if ang > 90:
            ang -= 180
        if ang < -90:
            ang += 180
        ax.text(p[0], p[1], k, fontsize=(ROAD_W[c] - 3) * u2pt * 0.95, rotation=ang,
                rotation_mode="anchor", ha="center", va="center", color=STYLE["text"], zorder=7)

    for k, p in m.buildings.items():
        fill(p, STYLE["bld"], STYLE["bld_edge"], 8)
        c = p.representative_point()
        ax.text(c.x, c.y, k, fontsize=5.0, ha="center", va="center", color=STYLE["text"], zorder=9)
    for k, p in {**m.parks, **m.water}.items():
        c = p.representative_point()
        ax.text(c.x, c.y + 8, k, fontsize=6.5, style="italic", ha="center", va="center",
                color="#2f5f3a" if k in m.parks else "#2b5f80", zorder=7)

    s = m.stats()
    head = (f"{m.title}   |   junctions {s['junctions']} (acute {s['acute (<70deg)']}), "
            f"dead ends {s['dead ends']}, buildings {s['buildings']}, parks {s['parks']}, "
            f"water {s['water']}, route pieces {s['route pieces']}   |   related pairs: "
            f"connected {s['connected street pairs']}, RCC {s['RCC related pairs']}, "
            f"DE9IM {s['DE9IM related pairs']}")
    fig.text(0.01, 1 - 20 / (H + 40) / 2, head, fontsize=7.2, va="center", color="#222")
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return s


# ---------------------------------------------------------------------------
# design A: one style per size
# ---------------------------------------------------------------------------
def a_small():
    """Planned grid, rotated, with a diagonal main road (Puducherry-like)."""
    m = Map("A_S", "A-S  planned grid + diagonal main road")
    xs = {"Mission St": 60, "Rue Dumas": 255, "Canal St": 470, "East Blvd": 790}
    m.street("West Blvd", [(60, 30), (60, 570)], "main")
    m.street("South St", [(60, 95), (790, 95)])
    m.street("Market St", [(60, 285), (790, 285)])
    m.street("North St", [(60, 515), (790, 515)])
    m.street("Rue Dumas", [("on", "South St", (255, 95)), ("on", "North St", (255, 515))])
    m.street("Canal St", [(470, 40), (470, 570)])
    m.street("East Blvd", [(790, 30), (790, 570)], "main")
    m.street("Cuddalore Rd", [("on", "South St", (180, 95)), ("on", "North St", (700, 515))], "main")
    m.street("Temple Ln", [("on", "Rue Dumas", (255, 405)), (360, 405)], "lane")
    m.street("Bazaar Ln", [("on", "Market St", (640, 285)), (640, 205)], "lane")
    m.street("Beach Ln", [("on", "Canal St", (470, 200)), (600, 200), (600, 160)], "lane")
    m.park_block("Bharathi Park", (150, 400), inset=12)
    m.inside("Monument", "Bharathi Park", 26, 26)
    m.frontage("Lighthouse", "East Blvd", 0.5, 1, 30, 20)
    m.frontage("Church", "Market St", 0.13, 1, 34, 26, shape="T")
    m.frontage("Post Office", "Market St", 0.62, -1, 36, 22)
    m.next_to("Bank", "Post Office", 24)
    m.frontage("Temple", "Cuddalore Rd", 0.42, -1, 30, 22, shape="notch")
    m.frontage("Hotel", "North St", 0.42, -1, 40, 22, shape="L")
    m.touching("Kiosk", "Canal St", 0.66, -1, 14, 16)
    m.frontage("Museum", "South St", 0.82, 1, 44, 30, shape="L")
    m.frontage("School", "Rue Dumas", 0.2, 1, 46, 28, shape="T")
    m.frontage("Cafe", "Market St", 0.88, -1, 26, 18)
    m.route_pts = ((60, 285), (790, 515))
    m.route = []
    m.rotate(-7)
    return m


def a_medium():
    """Winding hill town with a lake (Ooty-like): curved roads, Y-forks,
    a hairpin, few right angles."""
    m = Map("A_M", "A-M  winding hill town + lake")
    m.street("Coonoor Rd", [(20, 110), (170, 165), (300, 255), (430, 300), (565, 280),
                            (700, 330), (835, 430)], "main", curved=True)
    m.street("Commercial Rd", [("on", "Coonoor Rd", (170, 165)), (160, 280), (215, 380),
                               (195, 480), (250, 585)], curved=True)
    m.street("Church Hill Rd", [("on", "Coonoor Rd", (430, 300)), (405, 380), (455, 450),
                                (565, 480), (650, 545), (700, 590)], curved=True)
    m.street("Lake Rd", [("on", "Coonoor Rd", (300, 255)), (310, 150), (400, 85), (540, 85),
                         (625, 160), ("on", "Coonoor Rd", (565, 280))], curved=True)
    m.street("Garden Rd", [("on", "Coonoor Rd", (700, 330)), (750, 220), (815, 130), (840, 60)],
             "main", curved=True)
    m.street("Hill View Rd", [("on", "Commercial Rd", (215, 380)), (300, 425), (375, 410),
                              ("on", "Church Hill Rd", (455, 450))], curved=True)
    m.street("Ettines Rd", [("on", "Coonoor Rd", (700, 330)), (650, 400), (600, 430),
                            ("on", "Church Hill Rd", (565, 480))], curved=True)
    m.street("Club Rd", [("on", "Garden Rd", (750, 220)), (690, 185), (650, 120), (690, 70),
                         (760, 50)], "lane", curved=True)
    m.street("Bazaar Rd", [("on", "Commercial Rd", (160, 280)), (230, 300),
                           ("on", "Coonoor Rd", (300, 255))])
    m.street("Upper Rd", [("on", "Lake Rd", (400, 85)), (380, 30)], "lane")
    m.street("Cross Rd", [("on", "Commercial Rd", (195, 480)), (120, 505), (60, 470)], "lane", curved=True)
    m.street("Fern Hill Rd", [("on", "Hill View Rd", (300, 425)), (310, 510), (360, 560)], "lane", curved=True)
    m.street("Wenlock Rd", [("on", "Church Hill Rd", (650, 545)), (735, 500), (790, 520),
                            ("on", "Coonoor Rd", (835, 430))], curved=True)
    m.lake("Ooty Lake", 455, 175, 85, 48)
    m.park_block("Botanical Garden", (760, 400), inset=12)
    m.park_block("Davis Park", (120, 120) if False else (240, 225), inset=10)
    m.inside("Glass House", "Botanical Garden", 28, 18)
    m.frontage("Church", "Church Hill Rd", 0.18, 1, 32, 24, shape="T")
    m.frontage("Theatre", "Commercial Rd", 0.55, -1, 34, 22, shape="L")
    m.next_to("Clinic", "Theatre", 20)
    m.frontage("Boat House", "Lake Rd", 0.45, -1, 26, 16)
    m.touching("Kiosk", "Coonoor Rd", 0.62, 1, 14, 14)
    m.frontage("Station", "Coonoor Rd", 0.08, -1, 46, 18)
    m.parks["Rose Garden"] = Polygon(smooth([(45, 310), (120, 298), (140, 375), (148, 435),
                                             (95, 452), (50, 440)], 4, closed=True))
    m.scatter(["Hotel", "School", "Bank", "Market", "Office", "Cottage", "Library",
               "Temple", "Lodge", "Bakery", "Museum"])
    m.relations(["Bandstand", "Post Office", "Pharmacy", "Tea Stall", "Fruit Stall"], walls=2, touches=1)
    m.route_pts = ((20, 110), (700, 590))
    return m


def a_large():
    """Organic core inside a ring road, grid suburb outside, river and
    railway (Muenster-like)."""
    m = Map("A_L", "A-L  organic core + ring road + grid suburb, river, railway")
    cx, cy = 300, 305
    ring = [(cx + 205 * math.cos(a) * (1 + 0.08 * math.sin(3 * a)),
             cy + 175 * math.sin(a) * (1 + 0.06 * math.cos(2 * a)))
            for a in np.linspace(0, 2 * math.pi, 15)[:-1]]
    m.street("Ring", ring, "main", curved=True, closed=True)
    sq = Polygon([(cx - 38, cy - 22), (cx + 30, cy - 34), (cx + 44, cy + 18), (cx - 20, cy + 36)])
    m.parks["Cathedral Square"] = sq
    m.inside("Cathedral", "Cathedral Square", 40, 20, ang=12, dx=0.1)
    corners = [tuple(c) for c in sq.exterior.coords][:-1]
    m.street("Salzstr", [corners[1], (395, 250), (450, 215), ("on", "Ring", (505, 200))], curved=True)
    m.street("Rothenburg", [corners[0], (240, 240), (190, 190), ("on", "Ring", (150, 165))], curved=True)
    m.street("Domgasse", [corners[3], (255, 400), ("on", "Ring", (240, 478))], curved=True)
    m.street("Bogenstr", [corners[2], (390, 365), (430, 410), ("on", "Ring", (460, 440))], curved=True)
    m.street("Prinzipal", [corners[0], corners[1], corners[2], corners[3], corners[0]], "lane")
    m.street("Spiekerhof", [("on", "Rothenburg", (190, 190)), (210, 140), ("on", "Ring", (240, 132))], curved=True)
    m.street("Kirchgasse", [("on", "Domgasse", (255, 400)), (190, 380), ("on", "Ring", (105, 330))], curved=True)
    m.street("Alter Steinweg", [("on", "Salzstr", (450, 215)), (420, 160), ("on", "Ring", (380, 140))], curved=True)
    m.street("Mauritz", [("on", "Bogenstr", (430, 410)), (360, 440), ("on", "Domgasse", (255, 400))], "lane", curved=True)
    # suburb grid, east of the ring, rotated
    sub = Map("tmp", "")
    for i, x in enumerate((560, 640, 715, 790)):
        sub.street(f"Sued{i}", [(x, 40), (x, 560)])
    for j, y in enumerate((90, 210, 330, 450)):
        sub.street(f"Quer{j}", [(530, y), (830, y)])
    names = ["Geiststr", "Dahlweg", "Hammer Str", "Herdingstr", "Am Krug", "Turmstr", "Peterstr", "Paulstr"]
    sub.rotate(14, origin=(680, 300))
    ringline = m.streets["Ring"][0]
    for (k, (g, c)), nm in zip(sub.streets.items(), names):
        g = g.difference(ringline.buffer(1e-6)) if g.intersects(ringline) else g
        g = max(getattr(g, "geoms", [g]), key=lambda s: s.centroid.x)
        if g.intersects(ringline) or g.distance(ringline) < 40:
            pass
        m.streets[nm] = (g, c)
    m.street("Weseler Str", [("on", "Ring", (480, 450)), (600, 470), (700, 520), (840, 590)], "main", curved=True)
    m.street("Kolde-Ring", [("on", "Ring", (505, 200)), (600, 190), ("on", "Geiststr", (640, 180))], "main")
    m.river("Aa", [(10, 520), (90, 470), (150, 400), (130, 300), (180, 230), (150, 120), (210, 20)], 16)
    # no railway: the pipeline knows only lines (= streets) and polygons
    m.park_block("Suedpark", (735, 260), inset=10)
    m.inside("Pavilion", "Suedpark", 20, 16)
    m.auto_parks(["Promenade", "Schlossgarten"])
    m.frontage("Town Hall", "Salzstr", 0.3, 1, 36, 22, shape="T")
    m.next_to("Stadthaus", "Town Hall", 22)
    m.frontage("Theatre", "Rothenburg", 0.5, -1, 34, 22, shape="L")
    m.touching("Kiosk", "Domgasse", 0.5, 1, 12, 14)
    m.scatter(["Museum", "Library", "Bank", "Hotel", "School", "Gymnasium", "Church",
               "Market Hall", "Clinic", "Post Office", "Bakery", "Cafe", "Pharmacy",
               "Cinema", "Office", "Station", "Shop", "Lodge", "Garage", "Florist"],
              sizes=(18, 34, 12, 22))
    m.relations(["Orangery", "Chapel", "Bookshop", "Gallery", "Pub", "Hostel", "Kiosk 2",
                 "Newsstand"], walls=3, touches=2)
    m.route_pts = ((150, 165), (790, 450))
    return m


# ---------------------------------------------------------------------------
# design B: one mixed style, three sizes (procedural)
# ---------------------------------------------------------------------------
STREET_NAMES = ["Main St", "Mill Ln", "Station Rd", "Park Ave", "Church St", "High St",
                "Bridge St", "Market St", "Garden Rd", "Elm St", "Oak Ave", "King St",
                "Queen St", "School Ln", "Lake Rd", "Hill Rd", "Rose Ln", "Ash Grove",
                "Pine St", "Cedar Rd", "Willow Way", "Bay Rd", "North Rd", "South Rd"]
LANDMARKS = ["School", "Bank", "Hotel", "Museum", "Library", "Church", "Theatre", "Cafe",
             "Bakery", "Pharmacy", "Post Office", "Clinic", "Market", "Cinema", "Temple",
             "Office", "Station", "Shop", "Lodge", "Garage", "Florist", "Bookshop", "Gallery",
             "Pub", "Hostel", "Gym", "Bar", "Chapel", "Kiosk", "Mall", "Dentist", "Studio",
             "Laundry", "Salon"]


def b_map(size, seed):
    cfg = {"S": dict(cols=4, rows=3, lanes=2, bld=12, parks=2, river=False, rail=False, rot=8),
           "M": dict(cols=5, rows=4, lanes=3, bld=20, parks=3, river=True, rail=False, rot=-10),
           "L": dict(cols=7, rows=5, lanes=5, bld=32, parks=4, river=True, rail=True, rot=12)}[size]
    m = Map(f"B_{size}", f"B-{size}  mixed style, {size}", seed=seed)
    r = m.rng
    names = iter(STREET_NAMES)
    lm = iter(LANDMARKS)

    def spaced(n, lo, hi):
        w = [r.uniform(0.6, 1.5) for _ in range(n - 1)]
        s = sum(w)
        out, acc = [lo], lo
        for x in w:
            acc += (hi - lo) * x / s
            out.append(acc)
        return out

    xs, ys = spaced(cfg["cols"], 50, 800), spaced(cfg["rows"], 55, 545)
    jit = lambda: r.uniform(-14, 14)
    P = {(i, j): (x + jit(), y + jit()) for i, x in enumerate(xs) for j, y in enumerate(ys)}
    cols, rows = cfg["cols"], cfg["rows"]
    # drop some inner pieces so blocks merge (T-junctions, long blocks)
    drop_h = {(r.randrange(1, cols - 2), r.randrange(1, rows - 1)) for _ in range(cols // 2)}
    curved_row = r.randrange(1, rows - 1)
    for j in range(rows):
        run = []
        for i in range(cols):
            run.append(P[(i, j)])
            if (i, j) in drop_h or i == cols - 1:
                if len(run) > 1:
                    pts = run
                    if j == curved_row:
                        mid = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + r.choice((-1, 1)) * r.uniform(14, 26))
                               for a, b in zip(run, run[1:])]
                        pts = [q for pair in zip(run, mid) for q in pair] + [run[-1]]
                    m.street(next(names), pts, "minor", curved=(j == curved_row))
                run = [P[(i + 1, j)]] if (i, j) in drop_h and i + 1 < cols else []
    drop_v = {(r.randrange(1, cols - 1), r.randrange(0, rows - 1)) for _ in range(rows // 2)}
    for i in range(cols):
        run = []
        for j in range(rows):
            run.append(P[(i, j)])
            if (i, j) in drop_v or j == rows - 1:
                if len(run) > 1:
                    cls = "main" if i in (0, cols - 1) else "minor"
                    m.street(next(names), run, cls)
                run = [P[(i, j + 1)]] if (i, j) in drop_v and j + 1 < rows else []
    # diagonal main road across the grid, ending on the outer streets
    a = (P[(0, 0)][0] + 0.0, P[(0, 0)][1] + (P[(0, 1)][1] - P[(0, 0)][1]) * 0.55)
    b = (P[(cols - 1, rows - 1)][0], P[(cols - 1, rows - 2)][1] + (P[(cols - 1, rows - 1)][1] - P[(cols - 1, rows - 2)][1]) * 0.4)
    m.street(next(names), [a, b], "main")
    # dead-end lanes into blocks
    keys = [k for k, (g, c) in m.streets.items() if c == "minor"]
    for _ in range(cfg["lanes"]):
        for _ in range(50):
            k = r.choice(keys)
            p, d, n = frame(m.streets[k][0], r.uniform(0.25, 0.75))
            end = p + n * r.choice((-1, 1)) * r.uniform(45, 70)
            ln = LineString([tuple(p), tuple(end)])
            others = [g for kk, (g, c) in m.streets.items() if kk != k]
            if all(ln.distance(g) > 18 for g in others) and 20 < end[0] < W - 20 and 20 < end[1] < H - 20:
                m.streets[next(names)] = (ln, "lane")
                break
    m.rotate(cfg["rot"])
    m.clip()
    keys = [k for k in keys if k in m.streets]
    if cfg["river"]:
        y0 = r.uniform(150, 450)
        m.river("River", [(-10, y0), (200, y0 + r.uniform(-60, 60)), (420, y0 + r.uniform(-60, 60)),
                          (640, y0 + r.uniform(-60, 60)), (870, y0 + r.uniform(-40, 40))], 18)
    if cfg["rail"]:
        m.rail["Railway"] = LineString(smooth([(r.uniform(300, 500), -10), (r.uniform(500, 650), 300), (r.uniform(650, 820), 610)]))
    m.auto_parks(["Park", "Garden", "Green", "Common"][:cfg["parks"]])
    # route: across the map, between two far-apart junctions
    G = m.graph()
    m.route_pts = max(((u, v) for u in G.nodes for v in G.nodes if u < v and G.degree(u) >= 3 and G.degree(v) >= 3
                       and 60 < u[0] < W - 60 and 60 < v[0] < W - 60),
                      key=lambda uv: math.dist(*uv) * (0.6 + r.random()))
    # a third of the landmarks along the route's streets (a route passes landmarks)
    route = unary_union(m.route_path())
    on_route = [k for k, (g, _) in m.streets.items() if g.intersection(route).length > 20]
    n_rel = len(m.parks) + 2 + 2
    n_route = cfg["bld"] // 3
    m.scatter([next(lm) for _ in range(n_route)], near=on_route or None)
    m.scatter([next(lm) for _ in range(cfg["bld"] - n_rel - n_route)])
    m.relations([next(lm) for _ in range(n_rel)], walls=2, touches=2)
    return m


S_ALONG = 35.0

# Landmarks whose route order sat on a knife edge: a whole-map squash or
# shear (G2 / G3, meant as GMDA-only errors) flipped their Linear Ordering.
#   S  Hotel | Pharmacy share a wall exactly square to the route, so their
#      route intervals just met; the wall is tilted so they clearly overlap.
#   L  Post Office barely reached past the end of a route piece; it moves
#      along the route so it clearly does.
TILT_S = 5.0                 # shift of each shared-wall end along the route
POST_OFFICE_L = (-6.0, -6.0)


def close_corners(m, margin=6.0, reach=80.0):
    """A rotated grid clipped to the frame loses the corners that stick out:
    the two outer streets then end on the frame edge instead of meeting.
    Rebuild each such corner where the two streets' end segments meet."""
    def on_edge(p):
        return min(p[0], p[1], W - p[0], H - p[1]) <= margin + 1.0
    ends = []
    for k, (g, c) in m.streets.items():
        cs = list(g.coords)
        for idx in (0, -1):
            if on_edge(cs[idx]):
                ends.append((k, idx))
    joined = []
    for i, (a, ia) in enumerate(ends):
        for b, ib in ends[i + 1:]:
            if a == b or a in [j for p in joined for j in p] or b in [j for p in joined for j in p]:
                continue
            ca, cb = list(m.streets[a][0].coords), list(m.streets[b][0].coords)
            pa, qa = ca[ia], ca[1 if ia == 0 else -2]
            pb, qb = cb[ib], cb[1 if ib == 0 else -2]
            # intersection of the two end segments' lines
            d1, d2 = (pa[0] - qa[0], pa[1] - qa[1]), (pb[0] - qb[0], pb[1] - qb[1])
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-9:
                continue
            t = ((pb[0] - pa[0]) * d2[1] - (pb[1] - pa[1]) * d2[0]) / den
            x = (pa[0] + t * d1[0], pa[1] + t * d1[1])
            if math.dist(x, pa) > reach or math.dist(x, pb) > reach:
                continue
            ca[ia], cb[ib] = x, x
            m.streets[a] = (LineString(ca), m.streets[a][1])
            m.streets[b] = (LineString(cb), m.streets[b][1])
            joined.append((a, b))
    return joined


def through_corners(m, margin=6.0):
    """Annotation rule: a junction needs more than two streets; where two
    streets only meet end to end (a grid corner), one of them is one street
    in a sketch. Here such a corner is turned into a road leaving the map:
    one of the two streets runs on straight past the corner to the frame
    edge, the other ends on it (a T-junction, three pieces).
    Returns [(street extended, street ending on it)]."""
    box = Polygon([(margin, margin), (W - margin, margin), (W - margin, H - margin), (margin, H - margin)])
    out = []
    lines = {k: g for k, (g, _) in m.streets.items()}
    for k, g in list(lines.items()):
        for idx in (0, -1):
            cs = list(m.streets[k][0].coords)
            p = Point(cs[idx])
            meet = [j for j, h in lines.items() if j != k and h.distance(p) < 1e-6]
            if len(meet) != 1:
                continue
            j = meet[0]
            hj = list(m.streets[j][0].coords)
            if min(math.dist(hj[0], cs[idx]), math.dist(hj[-1], cs[idx])) > 1e-6:
                continue                        # j passes through: a T already
            # extend whichever of the two reaches the frame edge sooner
            best = None
            for s in (k, j):
                sc = list(m.streets[s][0].coords)
                e = 0 if math.dist(sc[0], cs[idx]) < 1e-6 else -1
                q = sc[1] if e == 0 else sc[-2]
                d = (sc[e][0] - q[0], sc[e][1] - q[1])
                n = math.hypot(*d)
                ray = LineString([sc[e], (sc[e][0] + d[0] / n * 2000, sc[e][1] + d[1] / n * 2000)])
                hit = ray.intersection(box.exterior)
                if hit.is_empty:
                    continue
                pts = [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", []))
                end = min(pts, key=lambda t: t.distance(Point(sc[e])))
                L = end.distance(Point(sc[e]))
                ext = LineString([sc[e], (end.x, end.y)])
                if any(h.intersects(ext) and h.intersection(ext).distance(Point(sc[e])) > 1e-6
                       for o, h in lines.items() if o != s):
                    continue                    # would cross another street
                if best is None or L < best[0]:
                    best = (L, s, e, (end.x, end.y))
            if best is None:
                continue
            _, s, e, end = best
            sc = list(m.streets[s][0].coords)
            sc = [end] + sc if e == 0 else sc + [end]
            m.streets[s] = (LineString(sc), m.streets[s][1])
            lines[s] = m.streets[s][0]
            out.append((s, k if s == j else j))
    return out


CLEAR = 10.0     # half a drawn road (8) plus a margin; schematic.CLEAR


def clear_road_bands(m, clear=CLEAR):
    """A building that does not touch a street but sits inside its drawn band
    reads as touching it: push it straight away from its nearest street until
    it is `clear` away, if that keeps its contacts with the other buildings
    and parks (touch / overlap / inside) as they were.
    Returns [(building, gap before, gap after)]."""
    from shapely.ops import nearest_points
    TOUCH = 1e-3                                  # the QA's own touch tolerance (DE9IM)
    lines = unary_union(m.lines())
    # buildings sharing a wall move together, so the shared wall stays
    groups, seen = [], set()
    for k in m.buildings:
        if k in seen:
            continue
        grp, todo = set(), [k]
        while todo:
            a = todo.pop()
            if a in grp:
                continue
            grp.add(a)
            todo += [j for j, o in m.buildings.items() if j not in grp and m.buildings[a].distance(o) <= TOUCH]
        seen |= grp
        groups.append(sorted(grp))
    moved = []
    for grp in groups:
        polys = {k: m.buildings[k] for k in grp}
        ds = {k: p.distance(lines) for k, p in polys.items()}
        if any(d <= TOUCH for d in ds.values()):
            continue                              # on a street: touching stays as it is
        k0 = min(ds, key=ds.get)
        d = ds[k0]
        if d >= clear:
            continue
        pb, pl = nearest_points(polys[k0], lines)
        vx, vy = pb.x - pl.x, pb.y - pl.y
        n = math.hypot(vx, vy)
        if n < 1e-9:
            continue
        step = clear - d + 0.5
        new = {k: affinity.translate(p, vx / n * step, vy / n * step) for k, p in polys.items()}
        others = {**{("b", j): o for j, o in m.buildings.items() if j not in grp},
                  **{("p", j): o for j, o in m.parks.items()}}
        same = all((polys[k].distance(o) <= TOUCH, polys[k].within(o)) == (new[k].distance(o) <= TOUCH, new[k].within(o))
                   for k in grp for o in others.values())
        if not (same and min(p.distance(lines) for p in new.values()) >= clear - 1e-6):
            # pushed away it comes too close to another street (or loses a
            # contact): shrink the group instead, about its point farthest from
            # the nearest street, so the near edge pulls back
            union = unary_union(list(polys.values()))
            far = max(union.exterior.coords if union.geom_type == "Polygon" else union.convex_hull.exterior.coords,
                      key=lambda q: Point(q).distance(lines))
            new = None
            for f in [x / 100 for x in range(97, 69, -3)]:
                cand = {k: affinity.scale(p, f, f, origin=far) for k, p in polys.items()}
                ok = all((polys[k].distance(o) <= TOUCH, polys[k].within(o)) == (cand[k].distance(o) <= TOUCH, cand[k].within(o))
                         for k in grp for o in others.values())
                if ok and min(p.distance(lines) for p in cand.values()) >= clear - 1e-6:
                    new = cand
                    break
            if new is None:
                continue
        m.buildings.update(new)
        moved.append(("+".join(grp), round(d, 1), round(min(p.distance(lines) for p in new.values()), 1)))

    # A building on one street but inside another street's band (e.g. at a
    # junction): slide it along the street it stands on until it is clear of
    # the others, keeping that street contact and its contacts with buildings.
    streets = {k: g for k, (g, _) in m.streets.items()}
    for k in list(m.buildings):
        b = m.buildings[k]
        on = [s for s, g in streets.items() if g.distance(b) <= TOUCH]
        near = [s for s, g in streets.items() if TOUCH < g.distance(b) < clear]
        if not on or not near:
            continue
        others = {**{("b", j): o for j, o in m.buildings.items() if j != k},
                  **{("p", j): o for j, o in m.parks.items()}}
        done = False
        for s in on:
            g = streets[s]
            t = g.project(b.centroid)
            a, c = g.interpolate(max(t - 5, 0)), g.interpolate(min(t + 5, g.length))
            ux, uy = c.x - a.x, c.y - a.y
            n = math.hypot(ux, uy)
            if n < 1e-9:
                continue
            for step in range(2, 41, 2):
                for sgn in (1, -1):
                    nb = affinity.translate(b, sgn * ux / n * step, sgn * uy / n * step)
                    ok = all(streets[o].distance(nb) <= TOUCH if o == s else
                             (streets[o].distance(nb) >= clear or streets[o].distance(nb) <= TOUCH and o in on)
                             for o in streets)
                    ok = ok and all(streets[o].distance(nb) <= TOUCH for o in [s])
                    ok = ok and all((b.distance(o) <= TOUCH, b.within(o)) == (nb.distance(o) <= TOUCH, nb.within(o))
                                    for o in others.values())
                    if ok:
                        m.buildings[k] = nb
                        moved.append((k + f" (slid {step} along {s})", 0.0, 0.0))
                        done = True
                        break
                if done:
                    break
            if done:
                break
    return moved


def through_streets(m, names, margin=6.0):
    """Dead-end side streets that, in a real town, go on: extend each from its
    dead end straight on to the frame edge, crossing whatever street is in
    the way. In a sketch, leaving such a street short of that crossing is a
    connection error that keeps the crossing itself (the far side remains),
    so junction GMDA stays the same. Returns [(street, new length)]."""
    box = Polygon([(margin, margin), (W - margin, margin), (W - margin, H - margin), (margin, H - margin)])
    out = []
    for k in names:
        if k not in m.streets:
            continue
        g, cls = m.streets[k]
        cs = list(g.coords)
        others = unary_union([h for j, (h, _) in m.streets.items() if j != k])
        for e in (0, -1):
            p = Point(cs[e])
            if others.distance(p) < 1e-6:
                continue                                # this end is a junction
            q = cs[1] if e == 0 else cs[-2]
            d = (cs[e][0] - q[0], cs[e][1] - q[1])
            n = math.hypot(*d)
            ray = LineString([cs[e], (cs[e][0] + d[0] / n * 2000, cs[e][1] + d[1] / n * 2000)])
            hit = ray.intersection(box.exterior)
            pts = [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", []))
            if not pts:
                continue
            end = min(pts, key=lambda t: t.distance(p))
            ext = LineString([cs[e], (end.x, end.y)])
            if any(b.intersects(ext.buffer(ROAD_W[cls] / 2)) for b in list(m.buildings.values()) + list(m.parks.values())):
                continue                                # a building or park in the way
            cs = [(end.x, end.y)] + cs if e == 0 else cs + [(end.x, end.y)]
        m.streets[k] = (LineString(cs), cls)
        out.append((k, round(LineString(cs).length, 1)))
    return out


def fit_frame(m, pad=14.0):
    """Shrink the whole map about the frame centre so every street stays
    pad inside the frame (a rebuilt corner may lie just outside it)."""
    x0, y0, x1, y1 = unary_union(m.lines()).bounds
    cx, cy = W / 2, H / 2
    f = min(1.0, (cx - pad) / max(cx - x0, x1 - cx), (cy - pad) / max(cy - y0, y1 - cy))
    if f >= 1.0:
        return 1.0
    sc = lambda g: affinity.scale(g, f, f, origin=(cx, cy))
    m.streets = {k: (sc(g), c) for k, (g, c) in m.streets.items()}
    for d in (m.buildings, m.parks, m.water, m.rail):
        for k in d:
            d[k] = sc(d[k])
    if m.route_pts:
        m.route_pts = tuple((cx + (q[0] - cx) * f, cy + (q[1] - cy) * f) for q in m.route_pts)
    return f


def fix_borderline(s_map, l_map, tilt=None, po=None):
    tilt = TILT_S if tilt is None else tilt
    po = POST_OFFICE_L if po is None else po
    if tilt:
        route = unary_union(s_map.route_path())
        h, p = s_map.buildings["Hotel"], s_map.buildings["Pharmacy"]
        wall = h.intersection(p)
        (ax, ay), (bx, by) = list(wall.coords)[0], list(wall.coords)[-1]
        seg = min(s_map.route_path(), key=lambda s: s.distance(h))
        (x0, y0), (x1, y1) = seg.coords[0], seg.coords[-1]
        n = math.hypot(x1 - x0, y1 - y0)
        dx, dy = (x1 - x0) / n * tilt, (y1 - y0) / n * tilt
        # the end nearer the route moves forward, the far end back (or the
        # other way round, whichever makes Hotel reach into Pharmacy's span)
        near_a = Point(ax, ay).distance(route) < Point(bx, by).distance(route)
        sgn = 1 if near_a else -1
        move = {(round(ax, 6), round(ay, 6)): (ax + sgn * dx, ay + sgn * dy),
                (round(bx, 6), round(by, 6)): (bx - sgn * dx, by - sgn * dy)}

        def mv(poly):
            return Polygon([move.get((round(x, 6), round(y, 6)), (x, y)) for x, y in poly.exterior.coords[:-1]])
        s_map.buildings["Hotel"], s_map.buildings["Pharmacy"] = mv(h), mv(p)
    if po and "Post Office" in l_map.buildings:
        l_map.buildings["Post Office"] = affinity.translate(l_map.buildings["Post Office"], *po)


def chosen_maps():
    """The base maps chosen for the sketch set: S from design B (mixed
    style), M and L from design A (hill town, ring city)."""
    s_map = None
    for seed in range(4, 200):                # first seed that is varied enough
        cand = b_map("S", seed)
        st = cand.stats()
        route = unary_union(cand.route_path())
        lines = unary_union(cand.lines())
        near = sum(1 for b in cand.buildings.values()
                   if b.distance(route) <= 35 and b.distance(lines) > 1)   # not touching a street
        if (len(cand.parks) == 2 and st["junctions"] >= 12 and st["acute (<70deg)"] >= 2
                and st["route pieces"] >= 4 and near >= 5):
            s_map = cand
            break
    s_map.name, s_map.title = "S", f"S  mixed style (B, seed {seed})"
    m_map = a_medium()
    m_map.name, m_map.title = "M", "M  winding hill town + lake (A-M)"
    l_map = a_large()
    l_map.name, l_map.title = "L", "L  organic core + ring road + grid suburb, river (A-L)"
    # spaced landmarks along each route (room for route errors Q1 / Q6);
    # added after the maps are chosen, so nothing else in them changes
    extra = ["Butcher", "Optician", "Hairdresser", "Toy Shop", "Tailor", "Pizzeria",
             "Bike Shop", "Bookstore", "Deli", "Ice Cream Shop"]
    # S: its short route is already lined with buildings, so its shops must also
    # keep a gap ALONG the route (else every detour shifts a neighbour's order)
    # S keeps its approved buildings: its route is short and cut into short
    # pieces, and extra shops there made route errors worse, not better
    for mp, n, along in ((m_map, 4, 0.0), (l_map, 5, 0.0)):
        got, room = 0, 28.0
        while got < n and room >= 16:          # less free space on a dense map
            got += mp.route_landmarks([e for e in extra if e not in mp.buildings], n - got, room, along)
            room -= 4.0
    # S: the rotated grid lost two corners to the frame; rebuild them
    # S: all four corners of the outer streets are junctions. The two corners
    # the frame cut off are rebuilt (and the map shrunk to fit), then at every
    # corner one of the two streets runs on past it to the frame edge, so the
    # other ends on it: a T-junction (annotation rule: a junction needs more
    # than two streets; two streets only meeting end to end are one street)
    close_corners(s_map)
    fit_frame(s_map)
    through_corners(s_map)
    # King St and Oak Ave were dead-end stubs off Bridge St; base maps rarely
    # have such cut-off streets: they now run on across Garden Rd to the edge
    through_streets(s_map, ["King St", "Oak Ave"])
    fix_borderline(s_map, l_map)
    for mp in (s_map, m_map, l_map):
        clear_road_bands(mp)
    return [s_map, m_map, l_map]


def main():
    os.makedirs(OUT, exist_ok=True)
    maps = chosen_maps() if "--all" not in sys.argv else \
        [a_small(), a_medium(), a_large(), b_map("S", 4), b_map("M", 7), b_map("L", 11)]
    for m in maps:
        s = render(m, os.path.join(OUT, m.name + ".png"))
        print(m.name, s)


if __name__ == "__main__":
    main()
