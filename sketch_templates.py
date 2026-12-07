"""Turn the chosen base map previews (base_preview.py) into sketch-set
templates in the format make_sketch_set.py uses.

SketchMapia drawing convention (what the pipeline expects):
  * streets meet end to end at a junction: a street ending on another is
    a T-junction, and the junction point is a vertex of the through street
    (split_at_junctions then splits the through street there);
  * at a crossing, one of the two streets is cut into two streets that both
    end at the crossing point (keys 'Name|1', 'Name|2', same display name);
  * route pieces are drawn in the direction of travel.

The route is a list of PIECE keys (after split_at_junctions, e.g.
'Main St#2'), in travel order: a route may enter and leave a street
part-way, so whole streets are not enough.
"""
import math

import networkx as nx
from shapely.geometry import LineString, MultiPoint, Point
from shapely.ops import unary_union

import base_preview as bp

EPS = 1e-6


def _pt(p):
    return (float(p[0]), float(p[1]))


def _insert_vertex(coords, p):
    """coords with p inserted on the segment it lies on (no-op if p is
    already a vertex). Returns (coords, inserted?)."""
    for q in coords:
        if math.dist(q, p) < EPS:
            return coords, False
    line = LineString(coords)
    best, idx = None, None
    for i, (a, b) in enumerate(zip(coords[:-1], coords[1:])):
        d = LineString([a, b]).distance(Point(p))
        if best is None or d < best:
            best, idx = d, i
    if best > 0.05:
        raise ValueError(f"point {p} is {best:.3f} off the street")
    return coords[:idx + 1] + [p] + coords[idx + 1:], True


def _crossings(a, b):
    """Points where two street lines meet."""
    x = LineString(a).intersection(LineString(b))
    if x.is_empty:
        return []
    geoms = getattr(x, "geoms", [x])
    pts = []
    for gm in geoms:
        if gm.geom_type == "Point":
            pts.append(_pt(gm.coords[0]))
        else:                                 # overlap: keep its ends
            pts.extend(_pt(c) for c in (gm.coords[0], gm.coords[-1]))
    return pts


# a street end this close to another street joins it: about 1.5 road widths,
# where the drawn gap between the two roads is narrower than a road
SNAP = 26.0


def snap_ends(st):
    """Street ends that look joined on the drawn map but are not, within
    SNAP of another street:
      * a short stub running on past a street it already meets is trimmed
        back to that junction;
      * an end stopping short of a street it does not meet is extended along
        its own direction onto that street (or, if that misses, moved onto
        its nearest point), so it becomes a real T-junction.
    Closed loops are left alone. Returns [(street, other, gap, action)]."""
    from shapely.ops import nearest_points, substring
    snapped = []
    for k in list(st):
        if math.dist(st[k][0], st[k][-1]) < EPS:
            continue                                       # a closed ring
        for idx in (0, -1):
            p = Point(st[k][idx])
            on = [j for j, c in st.items() if j != k and LineString(c).distance(p) < 1e-6]
            if on:
                # joined -- but maybe only to float precision, which the line
                # intersection used for junctions misses: share the vertex
                for j in on:
                    if not LineString(st[j]).intersects(LineString(st[k])) or \
                            min(math.dist(q, st[k][idx]) for q in st[j]) > EPS:
                        st[j], ins = _insert_vertex(st[j], st[k][idx])
                        if ins:
                            snapped.append((k, j, 0.0, "shared vertex"))
                continue
            me = LineString(st[k])
            if min(p.x, p.y, bp.W - p.x, bp.H - p.y) <= 7.0:
                continue                    # a road leaving the map at the frame edge
            # 1. a short stub past a street it meets: trim to the junction
            best = None
            for j, c in st.items():
                # the drawn gap is the end's distance to that street
                if j == k or LineString(c).distance(p) >= SNAP:
                    continue
                x = me.intersection(LineString(c))
                for gm in getattr(x, "geoms", [x]):
                    if gm.is_empty:
                        continue
                    for xy in gm.coords:
                        s = me.project(Point(xy))
                        stub = s if idx == 0 else me.length - s
                        if 1e-6 < stub < 2 * SNAP and (best is None or stub < best[0]):
                            best = (stub, j, s)
            if best is not None:
                stub, j, s = best
                cut = substring(me, s, me.length) if idx == 0 else substring(me, 0, s)
                st[k] = [_pt(q) for q in cut.coords]
                snapped.append((k, j, round(stub, 2), "trimmed"))
                continue
            # 2. a gap to a street it does not meet: extend onto it (a grid
            #    street running on past its last cross street stays as it is)
            others = {j: LineString(c) for j, c in st.items() if j != k and LineString(c).distance(me) > 1e-6}
            if not others:
                continue
            j, d = min(((j, L.distance(p)) for j, L in others.items()), key=lambda t: t[1])
            if d < 1e-6 or d >= SNAP:
                continue
            q = st[k][1] if idx == 0 else st[k][-2]          # previous vertex
            ux, uy = p.x - q[0], p.y - q[1]
            n = math.hypot(ux, uy)
            ray = LineString([(p.x, p.y), (p.x + ux / n * 2 * SNAP, p.y + uy / n * 2 * SNAP)])
            x = ray.intersection(others[j])
            pts = [gm for gm in getattr(x, "geoms", [x]) if gm.geom_type == "Point"]
            if pts:
                new = min(pts, key=lambda g_: g_.distance(p))
            else:
                new = nearest_points(others[j], p)[0]
            st[k][idx] = _pt(new.coords[0])
            snapped.append((k, j, round(d, 2), "extended"))
    _share_vertices(st)
    return snapped


def _share_vertices(st):
    """Every street end lying on another street (to float precision) gets
    an exact shared vertex: the end takes that street's vertex if one is
    there, else the end point is inserted into that street."""
    for k in list(st):
        for idx in (0, -1):
            p = st[k][idx]
            for j in list(st):
                if j == k or LineString(st[j]).distance(Point(p)) > 1e-6:
                    continue
                q = min(st[j], key=lambda v: math.dist(v, p))
                if math.dist(q, p) < 1e-6:
                    st[k][idx] = q                      # exactly that vertex
                else:
                    st[j], _ = _insert_vertex(st[j], p)


def merge_two_street_joins(st, classes):
    """Annotation rule: a junction needs more than two streets. Two streets
    that only meet end to end (no third street there) are one street turning
    a corner: merge them, keeping the longer one's key (and name).
    Returns [(kept, merged into it)]."""
    merged = []
    while True:
        found = None
        for a in st:
            for ia in (0, -1):
                p = st[a][ia]
                at = [b for b in st if b != a and LineString(st[b]).distance(Point(p)) < 1e-6]
                if len(at) != 1:
                    continue
                b = at[0]
                if math.dist(st[b][0], st[b][-1]) < EPS or math.dist(st[a][0], st[a][-1]) < EPS:
                    continue                     # a loop's two ends + the other street: 3 pieces
                if math.dist(st[b][0], p) < EPS:
                    ib = 0
                elif math.dist(st[b][-1], p) < EPS:
                    ib = -1
                else:
                    continue                     # b passes through p: a T, fine
                found = (a, ia, b, ib)
                break
            if found:
                break
        if not found:
            return merged
        a, ia, b, ib = found
        ca = st[a] if ia == -1 else st[a][::-1]          # ends at the join
        cb = st[b] if ib == 0 else st[b][::-1]           # starts at the join
        keep, drop = (a, b) if LineString(st[a]).length >= LineString(st[b]).length else (b, a)
        st[keep] = ca + cb[1:]
        del st[drop]
        if classes.get(drop) == "main":
            classes[keep] = "main"
        merged.append((keep, drop))


def _loop_from_junction(st):
    """A closed street (a ring) starts and ends at one point; make that point
    a real junction (where another street meets it), so the ring is not split
    where nothing meets it."""
    for k, c in st.items():
        if len(c) < 4 or math.dist(c[0], c[-1]) > EPS:
            continue
        others = [LineString(v) for j, v in st.items() if j != k]
        if any(o.distance(Point(c[0])) < 1e-6 for o in others):
            continue
        for i in range(1, len(c) - 1):
            if any(o.distance(Point(c[i])) < 1e-6 for o in others):
                st[k] = c[i:-1] + c[:i + 1]
                break


def node(streets, classes):
    """streets: {name: coords}. Returns ({key: coords}, {key: name}, {key: class})
    following the drawing convention above."""
    st = {k: [_pt(p) for p in v] for k, v in streets.items()}
    classes = dict(classes)
    snap_ends(st)
    merge_two_street_joins(st, classes)
    _loop_from_junction(st)
    rank = {"main": 2, "minor": 1, "lane": 0}
    cuts = {k: [] for k in st}
    keys = list(st)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            for p in _crossings(st[a], st[b]):
                end_a = any(math.dist(p, e) < 0.05 for e in (st[a][0], st[a][-1]))
                end_b = any(math.dist(p, e) < 0.05 for e in (st[b][0], st[b][-1]))
                if end_a and end_b:
                    continue
                if end_a:                      # a ends on b
                    e = min((st[a][0], st[a][-1]), key=lambda q: math.dist(q, p))
                    st[b], _ = _insert_vertex(st[b], e)
                elif end_b:
                    e = min((st[b][0], st[b][-1]), key=lambda q: math.dist(q, p))
                    st[a], _ = _insert_vertex(st[a], e)
                else:                          # crossing: cut the lower-ranked street
                    cut, through = (a, b) if (rank[classes[a]], -st[a].__len__()) <= (rank[classes[b]], -st[b].__len__()) else (b, a)
                    st[a], _ = _insert_vertex(st[a], p)
                    st[b], _ = _insert_vertex(st[b], p)
                    cuts[cut].append(p)
    out, names, cls = {}, {}, {}
    for k, coords in st.items():
        if not cuts[k]:
            out[k], names[k], cls[k] = coords, k, classes[k]
            continue
        closed = math.dist(coords[0], coords[-1]) < EPS
        idx = sorted(i for i, q in enumerate(coords) if any(math.dist(q, c) < EPS for c in cuts[k]))
        if closed:                             # a loop: rotate so it starts at a cut
            s = idx[0]
            coords = coords[s:-1] + coords[:s + 1]
            idx = sorted(i for i, q in enumerate(coords) if any(math.dist(q, c) < EPS for c in cuts[k]))
            idx = [i for i in idx if 0 < i < len(coords) - 1]
        bounds = [0] + idx + [len(coords) - 1]
        n = 0
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e > s:
                n += 1
                key = f"{k}|{n}"
                out[key], names[key], cls[key] = coords[s:e + 1], k, classes[k]
    return out, names, cls


def _ring(poly):
    return [_pt(p) for p in list(poly.exterior.coords)[:-1]]


def to_template(m, name):
    """Map (base_preview.Map) -> template dict for make_sketch_set."""
    import make_sketch_set as ms
    streets, names, classes = node({k: list(g.coords) for k, (g, _) in m.streets.items()},
                                   {k: c for k, (_, c) in m.streets.items()})
    # route: shortest path between the preview's route points, as (a, b) node pairs
    G = nx.Graph()
    for k, c in streets.items():
        G.add_edge(c[0], c[-1]) if False else None
    pieces = ms.split_at_junctions(streets)
    for pk, c in pieces.items():
        G.add_edge(tuple(c[0]), tuple(c[-1]), key=pk, w=LineString(c).length)
    near = lambda xy: min(G.nodes, key=lambda q: math.dist(q, xy))
    path = nx.shortest_path(G, near(m.route_pts[0]), near(m.route_pts[1]), weight="w")
    hops = list(zip(path, path[1:]))
    # orient every street carrying route pieces in the direction of travel
    flip = {}
    for a, b in hops:
        pk = G[a][b]["key"]
        street = pk.split("#", 1)[0]
        forward = math.dist(tuple(pieces[pk][0]), a) < EPS
        if street in flip and flip[street] != (not forward):
            raise ValueError(f"route runs both ways along {street}")
        flip[street] = not forward
    for street, f in flip.items():
        if f:
            streets[street] = streets[street][::-1]
    pieces = ms.split_at_junctions(streets)
    by_ends = {(tuple(c[0]), tuple(c[-1])): pk for pk, c in pieces.items()}
    route = []
    for a, b in hops:
        pk = by_ends.get((a, b))
        if pk is None:
            raise ValueError(f"route hop {a}->{b} not found after orientation")
        route.append(pk)
    tpl = {
        "name": name,
        "streets": streets,
        "street_names": names,
        "street_classes": classes,
        "route": route,
        "landmarks": {k: _ring(p) for k, p in m.buildings.items()},
        "landmark_names": {k: k for k in m.buildings},
        "parks": {k: _ring(p) for k, p in m.parks.items()},
        "park_names": {k: k for k in m.parks},
        "water": {k: _ring(p) for k, p in m.water.items()},
        "water_names": {k: k for k in m.water},
        "slots": {},
    }
    return tpl


# Street parts with their own name (a street often changes name at a
# crossing): S's King St and Oak Ave east of Garden Rd. Gives the name-swap
# error a labelled pair there.
PART_NAMES = {"S": {"King St|2": "Station Rd", "Oak Ave|2": "Lime Ave"}}


# Streets split into parts at junctions (all parts keep their name), so a
# route stretch is a street part of its own and can swap names with a nearby
# street piece by piece. S: Elm St at High St (the route stretch east of High
# St). M: Main Rd (key Coonoor Rd) before its pieces 1 and 3 (its last two
# route pieces before the route turns onto Church St). A value is a street
# whose end marks the split, or a list of piece numbers that start a part.
SPLIT_STREETS = {"S": {"Elm St": "High St|1"}, "M": {"Coonoor Rd": [1, 3]}}


def split_street(tpl, key, at):
    """key -> key|1, key|2, ... at the vertex it shares with street at's end,
    or (at a list) where its pieces at[0], at[1], ... start."""
    import make_sketch_set as ms
    coords = [tuple(p) for p in tpl["streets"][key]]
    old = ms.split_at_junctions(tpl["streets"])
    if isinstance(at, str):
        cuts = {tuple(tpl["streets"][at][0]), tuple(tpl["streets"][at][-1])}
    else:
        cuts = {tuple(old[f"{key}#{n}"][0]) for n in at}
    idx = [j for j, p in enumerate(coords[1:-1], 1) if p in cuts]
    assert idx and (isinstance(at, str) or len(idx) == len(cuts)), (key, at)
    bounds = [0] + idx + [len(coords) - 1]
    parts = [f"{key}|{n + 1}" for n in range(len(bounds) - 1)]
    streets = {k: v for k, v in tpl["streets"].items() if k != key}
    for pk, a, b in zip(parts, bounds, bounds[1:]):
        streets[pk] = coords[a:b + 1]
    new = ms.split_at_junctions(streets)
    by_ends = {(tuple(c[0]), tuple(c[-1])): pk for pk, c in new.items()}
    tpl["route"] = [by_ends[(tuple(old[pk][0]), tuple(old[pk][-1]))] for pk in tpl["route"]]
    tpl["streets"] = streets
    for field in ("street_names", "street_classes"):
        if key in tpl.get(field, {}):
            v = tpl[field].pop(key)
            for pk in parts:
                tpl[field][pk] = v


def chosen_templates():
    out = {m.name: generic_names(to_template(m, m.name)) for m in bp.chosen_maps()}
    for name, splits in SPLIT_STREETS.items():
        for key, at in splits.items():
            split_street(out[name], key, at)
    for name, parts in PART_NAMES.items():
        for k, nm in parts.items():
            assert k in out[name]["street_names"], k
            out[name]["street_names"][k] = nm
    return out


if __name__ == "__main__":
    for k, t in chosen_templates().items():
        print(k, "streets", len(t["streets"]), "route", t["route"])


def with_schematic(tpl):
    """Add the relation-preserving schematized base (sketches start from it)."""
    import make_sketch_set as ms
    from schematic import schematize_safe
    route_keys = {k.split("#", 1)[0] for k in tpl["route"]}
    tpl["schematic"], tpl["schematic_stats"] = schematize_safe(ms._cell(tpl), route_keys)
    return tpl


# Display names: generic, never a real place (the previews borrowed some
# names from real towns). Keys stay as they are; only labels change.
GENERIC = {
    # streets, M
    "Bazaar Rd": "Market St", "Church Hill Rd": "Church St", "Club Rd": "Club Ln",
    "Commercial Rd": "High St", "Coonoor Rd": "Main Rd", "Ettines Rd": "Station Rd",
    "Fern Hill Rd": "Fern Ln", "Hill View Rd": "Hill Rd", "Upper Rd": "Upper Ln",
    "Wenlock Rd": "North Rd",
    # streets, L
    "Alter Steinweg": "Old St", "Am Krug": "Inn St", "Bogenstr": "Bow St",
    "Dahlweg": "Valley Rd", "Domgasse": "Cathedral Ln", "Geiststr": "First Ave",
    "Hammer Str": "Second Ave", "Herdingstr": "Third Ave", "Kirchgasse": "Church Ln",
    "Kolde-Ring": "Link Rd", "Mauritz": "East Ln", "Paulstr": "Oak St", "Peterstr": "Elm St",
    "Prinzipal": "Square Ln", "Ring": "Ring Rd", "Rothenburg": "Castle St", "Salzstr": "Salt St",
    "Spiekerhof": "Mill Ln", "Turmstr": "Tower St", "Weseler Str": "West Rd",
    # parks and water
    "Botanical Garden": "Garden", "Davis Park": "Park", "Rose Garden": "Green",
    "Cathedral Square": "Square", "Suedpark": "Park", "Promenade": "Green",
    "Ooty Lake": "Lake", "Aa": "River",
    # landmarks
    "Glass House": "Greenhouse", "Stadthaus": "Court", "Orangery": "Tea Room",
    "Gymnasium": "Gym",
}


def generic_names(tpl):
    for field in ("street_names", "park_names", "water_names", "landmark_names"):
        tpl[field] = {k: GENERIC.get(v, v) for k, v in tpl.get(field, {}).items()}
    return tpl
