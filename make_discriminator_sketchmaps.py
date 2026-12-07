#!/usr/bin/env python3
"""
Discriminator sketch maps for Qualitative Accuracy (QA) vs. GMDA.

Group A  QA wins     no landmark bounding box and no junction is added,
                     removed or moved, so landmark GMDA and junction GMDA
                     are both identical to the control.
  A2  Wrong block       Main St detours around L2 between existing junctions (sample sheet)
  A3  Connectedness     East Ave stops short of Main St (sample sheet)
  A4  RCC               park outline drawn around the cafe, not over it
  A5  DE9IM             West Ave bows around the kiosk it touches
  A6  OPRA              Mill Ln leaves North St at a different angle

Group B  GMDA wins   metric distortion; every QA relation is preserved.
  B1  Rotation          20 degrees (shrunk 0.85 to fit the sheet)
  B2  Upside down       180 degrees (sample sheet: CanOrg)
  B3  Anisotropic scale x squeezed to 0.7
  B4  Landmark jitter   landmarks nudged inside their blocks
  B5  Shear             y += 0.1 (x - 425), whole map
  B6  Translate+rotate  +40 east, 8 degrees
  B7  Diagonal street   First Ln drawn diagonal, its landmark follows (sample sheet)
  B8  Shop spacing      shops re-spaced within their Main St segments (sample sheet)

Combinations (appended, so the sketches above keep their render seeds)
  A7  RCC + DE9IM       A4 + A5
  A8  Block + connect   A2 + A3
  A9  Block + RCC       A2 + A4
  A10 All QA errors     A2 + A3 + A4 + A5 + A6
  B9  Jitter + shear    B4 (L3 nudged east) + B5
  B10 Diagonal+spacing  B7 + B8
  B11 Scale + rotate    B3 then B1
Group D  both detect  one QA error plus one distortion.
  D1  A4 + B1           D2  A6 + B8
  D3  A2 + B2           D4  A3 + B4
  D5  shop L2 moved to the Main St segment before First Ln
(A1, the route drawn in reverse, was removed: in the app the route order,
and so its direction, is copied from the base map.)

C0  Control            the base map itself

Coordinates are in the SketchMapia editor space: x in [0, 850],
y in [0, 600], y pointing up.

Run:    python make_discriminator_sketchmaps.py [output_dir]
Verify: python check_discriminator_sketchmaps.py [output_dir]
Needs:  numpy, matplotlib, shapely.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from copy import deepcopy

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "discriminator_set")

W, H = 850, 600
PX = 2
DPI = 200
U2PT = 72.0 * PX / DPI
CENTRE = (425.0, 300.0)
FONTS_DIR = os.path.join(HERE, "fonts")
FONT_FILES = ["PatrickHand-Regular.ttf", "Kalam-Regular.ttf",
              "ShadowsIntoLight.ttf", "ArchitectsDaughter-Regular.ttf",
              "IndieFlower-Regular.ttf", "ComingSoon-Regular.ttf",
              "GochiHand-Regular.ttf"]
FONT_SCALE = {"Kalam-Regular.ttf": 0.92, "ArchitectsDaughter-Regular.ttf": 0.86,
              "IndieFlower-Regular.ttf": 0.95, "ComingSoon-Regular.ttf": 0.86,
              "ShadowsIntoLight.ttf": 1.0, "PatrickHand-Regular.ttf": 1.0,
              "GochiHand-Regular.ttf": 0.98}
INKS = ["#1b1b1b", "#20233a", "#2a2a2a", "#1c2b4a", "#262220"]

# ---------------------------------------------------------------------------
# BASE MAP
# ---------------------------------------------------------------------------
# Order matters: the QA connectedness test only recognises a T-junction when
# the street that ENDS on the other one comes first, so T-streets lead.
BASE_STREETS = {
    # Angled in the base; B7 straightens it, as sketchers usually do.
    "s_T1": [(300.0, 300.0), (360.0, 540.0)],
    "s_T2": [(520.0, 300.0), (520.0, 540.0)],
    "s_M":  [(80.0, 300.0), (770.0, 300.0)],      # the route
    "s_S":  [(80.0, 60.0), (546.0, 60.0)],
    "s_N":  [(80.0, 540.0), (770.0, 540.0)],
    "s_W":  [(80.0, 60.0), (80.0, 540.0)],
    "s_E":  [(546.0, 60.0), (770.0, 300.0)],
    # Dead-end lane joined end to end with North St: an OPRA relation whose
    # far end is not a junction, so its angle can change without moving any
    # junction.
    "s_X":  [(770.0, 540.0), (800.0, 440.0)],
    # Makes both east corners three-way junctions, so East Ave can be drawn
    # disconnected while every junction point still exists.
    "s_EA": [(770.0, 300.0), (770.0, 540.0)],
    # Third street at the Main St / Station Rd / East Ave corner. When A3
    # cuts East Ave off, the corner still has three streets, so the
    # validation service (which merges nodes where only two lines meet)
    # keeps it as a junction and junction GMDA is unchanged.
    "s_Q":  [(770.0, 300.0), (835.0, 300.0)],
}
ROUTE_KEYS = {"s_M"}
STREET_NAMES = {"s_S": "South St", "s_M": "Main St", "s_N": "North St",
                "s_W": "West Ave", "s_T1": "First Ln", "s_T2": "Second Ln",
                "s_E": "Station Rd", "s_X": "Mill Ln", "s_EA": "East Ave",
                "s_Q": "Quay St"}


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


BASE_LANDMARKS = {
    "L1": rect(150.0, 250.0, 210.0, 285.0),   # shops, 15 south of Main St
    "L2": rect(360.0, 250.0, 420.0, 285.0),
    "L3": rect(580.0, 250.0, 640.0, 285.0),
    "L4": rect(610.0, 410.0, 670.0, 470.0),   # cafe inside the park
    "L5": rect(80.0, 90.0, 120.0, 130.0),     # kiosk touching West Ave
    "L6": rect(365.0, 480.0, 405.0, 520.0),   # church 15 east of First Ln at y=500
}
LANDMARK_NAMES = {"L1": "L1", "L2": "L2", "L3": "L3", "L4": "Cafe",
                  "L5": "Kiosk", "L6": "Church"}
PARK = rect(560.0, 360.0, 720.0, 520.0)

# ---------------------------------------------------------------------------
# GEOMETRY HELPERS
# ---------------------------------------------------------------------------
def _on_segment(p, a, b, eps=1e-9):
    (px, py), (ax, ay), (bx, by) = p, a, b
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if abs(cross) > eps * max(1.0, math.hypot(bx - ax, by - ay)):
        return False
    dot = (px - ax) * (bx - ax) + (py - ay) * (by - ay)
    return 0 < dot < (bx - ax) ** 2 + (by - ay) ** 2


def add_contact_vertices(streets, polygons):
    """Write every street endpoint / polygon vertex that lies inside another
    street's segment into that street as a vertex. Shared points then map to
    bit-identical coordinates under any transform, so contacts stay exact."""
    points = [c[0] for c in streets.values()] + [c[-1] for c in streets.values()]
    for ring in polygons:
        points.extend(ring)
    out = {}
    for k, coords in streets.items():
        new = [coords[0]]
        for a, b in zip(coords[:-1], coords[1:]):
            inner = {p for p in points if _on_segment(p, a, b)}
            seg2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
            new.extend(sorted(inner, key=lambda p: ((p[0] - a[0]) * (b[0] - a[0])
                                                    + (p[1] - a[1]) * (b[1] - a[1])) / seg2))
            new.append(b)
        out[k] = new
    return out


def with_contacts(cell):
    polys = list(cell["landmarks"].values()) + [cell["park"]]
    cell["streets"] = add_contact_vertices(cell["streets"], polys)
    return cell


def split_at_contacts(streets):
    """Split each street at interior vertices that coincide with another
    street's endpoint. After this, every T-junction becomes an end-to-end
    meeting of two or more street pieces -- the SketchMapia convention that
    makes OPRA fire at T-junctions (the validation service enforces it in
    the real app). Keys for split pieces get a '#<i>' suffix."""
    endpoints = set()
    for coords in streets.values():
        endpoints.add(tuple(coords[0]))
        endpoints.add(tuple(coords[-1]))
    out = {}
    for k, coords in streets.items():
        own_ends = {tuple(coords[0]), tuple(coords[-1])}
        pieces, current = [], [coords[0]]
        for i in range(1, len(coords) - 1):
            current.append(coords[i])
            if tuple(coords[i]) in endpoints and tuple(coords[i]) not in own_ends:
                pieces.append(current)
                current = [coords[i]]
        current.append(coords[-1])
        pieces.append(current)
        if len(pieces) == 1:
            out[k] = pieces[0]
        else:
            # Sort pieces by their geographic footprint (westernmost-southernmost
            # first) so IDs stay stable when the polyline is drawn in reverse
            # (A1). Without this, s_M#0 means "first drawn piece" rather than
            # "westernmost piece", and reversing the route shuffles junction
            # memberships -- shifting junction GMDA away from 1.0.
            pieces.sort(key=lambda p: (min(x for x, _ in p),
                                        min(y for _, y in p)))
            for i, p in enumerate(pieces):
                out[f"{k}#{i}"] = p
    return out


def _base_key(k):
    return k.split("#", 1)[0]


def rotate_about(pts, deg, scale=1.0, cx=CENTRE[0], cy=CENTRE[1]):
    rad = math.radians(deg)
    c, s = math.cos(rad) * scale, math.sin(rad) * scale
    return [(round(cx + c * (x - cx) - s * (y - cy), 2),
             round(cy + s * (x - cx) + c * (y - cy), 2)) for x, y in pts]


def rotate_180(pts, cx=CENTRE[0], cy=CENTRE[1]):
    return [(2 * cx - x, 2 * cy - y) for x, y in pts]


def scale_about(pts, sx, sy, cx=CENTRE[0], cy=CENTRE[1]):
    return [(round(cx + (x - cx) * sx, 2), round(cy + (y - cy) * sy, 2))
            for x, y in pts]


def shear_y(pts, k, x0=CENTRE[0]):
    return [(x, round(y + k * (x - x0), 2)) for x, y in pts]


def translate(pts, dx, dy):
    return [(round(x + dx, 2), round(y + dy, 2)) for x, y in pts]


def base_cell():
    c = with_contacts(dict(streets=deepcopy(BASE_STREETS),
                           landmarks=deepcopy(BASE_LANDMARKS),
                           park=deepcopy(PARK)))
    c["streets"] = split_at_contacts(c["streets"])
    return c


def transform_all(apply_fn):
    b = base_cell()
    return dict(streets={k: apply_fn(v) for k, v in b["streets"].items()},
                landmarks={k: apply_fn(v) for k, v in b["landmarks"].items()},
                park=apply_fn(b["park"]))


def edit(streets=None, landmarks=None, park=None):
    s = deepcopy(BASE_STREETS)
    s.update(streets or {})
    lm = deepcopy(BASE_LANDMARKS)
    lm.update(landmarks or {})
    c = with_contacts(dict(streets=s, landmarks=lm,
                           park=deepcopy(park or PARK)))
    c["streets"] = split_at_contacts(c["streets"])
    return c


# BASE_ORDER / BASE_ID need the split base, so compute now that helpers exist.
_BASE_SPLIT = base_cell()
BASE_ORDER = (list(_BASE_SPLIT["streets"]) + ["park"]
              + list(_BASE_SPLIT["landmarks"]))
BASE_ID = {k: i + 1 for i, k in enumerate(BASE_ORDER)}


# ---------------------------------------------------------------------------
# PER-SKETCH DEFINITIONS
# ---------------------------------------------------------------------------
def sketch_C0():
    return base_cell()


# Edits reused by the single-aspect sketches and the combinations.
ROUTE_DETOUR = [(80.0, 300.0), (300.0, 300.0), (300.0, 225.0),
                (520.0, 225.0), (520.0, 300.0), (770.0, 300.0)]
EAST_AVE_SHORT = [(770.0, 325.0), (770.0, 540.0)]
PARK_AROUND_CAFE = [(560.0, 360.0), (720.0, 360.0), (720.0, 520.0), (690.0, 520.0),
                    (690.0, 395.0), (595.0, 395.0), (595.0, 520.0), (560.0, 520.0)]
WEST_AVE_BOW = [(80.0, 60.0), (80.0, 80.0), (62.0, 95.0),
                (62.0, 125.0), (80.0, 140.0), (80.0, 540.0)]
MILL_LN_SHALLOW = [(770.0, 540.0), (840.0, 500.0)]
FIRST_LN_STRAIGHT = [(300.0, 300.0), (300.0, 540.0)]
CHURCH_FOLLOWS = rect(315.0, 480.0, 355.0, 520.0)
# Shops re-spaced, each staying beside its own Main St segment (B8): the
# order of the shops and their segment are unchanged.
SHOPS_RESPACED = {"L1": rect(110.0, 250.0, 170.0, 285.0),
                  "L2": rect(440.0, 250.0, 500.0, 285.0),
                  "L3": rect(640.0, 250.0, 700.0, 285.0)}
# The same, but L2 moved past the First Ln junction onto the segment before
# it (D5): still after L1 and before L3, but beside a different segment.
SHOPS_OTHER_SEGMENT = {"L1": rect(110.0, 250.0, 170.0, 285.0),
                       "L2": rect(225.0, 250.0, 285.0, 285.0),
                       "L3": rect(640.0, 250.0, 700.0, 285.0)}
JITTER = {"L1": (-15, -8), "L2": (12, -6), "L3": (-10, -10),
          "L4": (-12, 0), "L5": (0, 12), "L6": (12, -10)}


def transform_cell(cell, apply_fn):
    """Apply one point transform to every street, landmark and the park."""
    return dict(streets={k: apply_fn(v) for k, v in cell["streets"].items()},
                landmarks={k: apply_fn(v) for k, v in cell["landmarks"].items()},
                park=apply_fn(cell["park"]))


def jitter(cell, moves=JITTER):
    """Nudge landmarks inside their blocks (B4's moves by default)."""
    for k, (dx, dy) in moves.items():
        cell["landmarks"][k] = translate(cell["landmarks"][k], dx, dy)
    return with_contacts(cell)


def sketch_A2():
    """Sample sheet (buildings in a different block). Between the existing
    First Ln and Second Ln junctions Main St detours south around L2, so L2
    sits in the block north of the route. No junction is added or moved."""
    return edit(streets={"s_M": ROUTE_DETOUR})


def sketch_A3():
    """Sample sheet (street connectedness). East Ave is drawn stopping 25 units
    short of Main St. The junction there survives through Main St and
    Station Rd, so no junction disappears."""
    return edit(streets={"s_EA": EAST_AVE_SHORT})


def sketch_A4():
    """Park outline drawn around the cafe instead of over it: L4 is outside
    the park (dc) instead of inside (ntpp). The park keeps its bounding box,
    which is all GMDA sees."""
    return edit(park=PARK_AROUND_CAFE)


def sketch_A5():
    """West Ave bows 18 units west around the kiosk, so the kiosk no longer
    touches it. Its junctions stay where they are."""
    return edit(streets={"s_W": WEST_AVE_BOW})


def sketch_A6():
    """Mill Ln drawn leaving the North St / East Ave corner at a shallow angle
    instead of a steep one. The junction stays; only the lane's dead end
    moves."""
    return edit(streets={"s_X": MILL_LN_SHALLOW})


def sketch_B1():
    return transform_all(lambda p: rotate_about(p, 20, scale=0.85))


def sketch_B2():
    """Sample sheet (CanOrg). The whole map drawn upside down, as a sketcher
    who orients the map to their direction of travel would."""
    return transform_all(rotate_180)


def sketch_B3():
    return transform_all(lambda p: scale_about(p, 0.7, 1.0))


def sketch_B4():
    """Landmarks nudged inside their blocks. Moves keep every contact,
    every side-of-route and the order along the route."""
    return jitter(base_cell())


def sketch_B5():
    return transform_all(lambda p: shear_y(p, 0.1))


def sketch_B6():
    return transform_all(lambda p: translate(rotate_about(p, 8), 40, 0))


def sketch_B7():
    """Sample sheet (RotBias). First Ln, angled in the base, drawn straight
    (vertical); the church beside it follows. The south end stays at
    (300, 300) and the north end slides 60 units west. The chord angle goes
    from arctan2(240, 60) ~ 76 deg to 90 deg, a 14 deg shift that stays
    inside the OPRA bins at both the Main St and North St junctions
    (left_of / right_of, 44 deg wide), so QA is silent while the North St
    junction and the church move for GMDA."""
    return edit(streets={"s_T1": FIRST_LN_STRAIGHT},
                landmarks={"L6": CHURCH_FOLLOWS})


def sketch_B8():
    """Sample sheet (DistAcc). Shops re-spaced along Main St with their order,
    side and street segment unchanged: L1 to the west, L2 and L3 to the east
    of their segments."""
    return edit(landmarks=SHOPS_RESPACED)


# --- Combinations --------------------------------------------------------
# A: several QA errors at once; still no bounding box or junction moved.
def sketch_A7():
    """A4 + A5: park drawn around the cafe and West Ave bowed off the kiosk."""
    return edit(streets={"s_W": WEST_AVE_BOW}, park=PARK_AROUND_CAFE)


def sketch_A8():
    """A2 + A3: Main St detours around L2 and East Ave stops short."""
    return edit(streets={"s_M": ROUTE_DETOUR, "s_EA": EAST_AVE_SHORT})


def sketch_A9():
    """A2 + A4: Main St detours around L2 and park drawn around the cafe."""
    return edit(streets={"s_M": ROUTE_DETOUR}, park=PARK_AROUND_CAFE)


def sketch_A10():
    """Every A error at once: the detouring route, East Ave short, park
    around the cafe, West Ave off the kiosk, Mill Ln shallow."""
    return edit(streets={"s_M": ROUTE_DETOUR, "s_EA": EAST_AVE_SHORT,
                         "s_W": WEST_AVE_BOW, "s_X": MILL_LN_SHALLOW},
                park=PARK_AROUND_CAFE)


# B: several distortions at once; every QA relation still preserved.
def sketch_B9():
    """B4 + B5: landmarks nudged, then the whole map sheared. L3 is nudged
    east rather than west (B4): the shear tilts the route, so the park's
    projection onto it slides west, and with L3 also moved west the park
    would no longer contain L3 along the route (a real LinearOrdering
    change)."""
    moves = dict(JITTER, L3=(10, -10))
    return transform_cell(jitter(base_cell(), moves), lambda p: shear_y(p, 0.1))


def sketch_B10():
    """B7 + B8: First Ln drawn straight (church follows), shops re-spaced."""
    return edit(streets={"s_T1": FIRST_LN_STRAIGHT},
                landmarks=dict(SHOPS_RESPACED, L6=CHURCH_FOLLOWS))


def sketch_B11():
    """B3 + B1: x squeezed to 0.7, then rotated 20 degrees (shrunk 0.85)."""
    return transform_cell(base_cell(), lambda p: rotate_about(
        scale_about(p, 0.7, 1.0), 20, scale=0.85))


# D: one QA error plus one distortion; both methods should detect.
def sketch_D1():
    """A4 + B1: park around the cafe, whole map rotated 20 degrees."""
    return transform_cell(sketch_A4(), lambda p: rotate_about(p, 20, scale=0.85))


def sketch_D2():
    """A6 + B8: Mill Ln shallow and the shops re-spaced."""
    return edit(streets={"s_X": MILL_LN_SHALLOW}, landmarks=SHOPS_RESPACED)


def sketch_D3():
    """A2 + B2: Main St detours around L2 on a map drawn upside down."""
    return transform_cell(sketch_A2(), rotate_180)


def sketch_D4():
    """A3 + B4: East Ave stops short and the landmarks are nudged."""
    return jitter(sketch_A3())


def sketch_D5():
    """L2 moved past the First Ln junction onto the Main St segment before
    it. Its order among the shops is kept, but it is now beside a different
    street segment: a Linear Ordering change (segment - landmark) that also
    moves its bounding box (GMDA). This was B8 before Linear Ordering
    related landmarks to street segments."""
    return edit(landmarks=SHOPS_OTHER_SEGMENT)


SKETCHES = [
    ("C0_control",             "C", sketch_C0),
    ("A2_wrong_block",         "A", sketch_A2),
    ("A3_connectedness",       "A", sketch_A3),
    ("A4_rcc_park_outline",    "A", sketch_A4),
    ("A5_de9im_contact",       "A", sketch_A5),
    ("A6_opra_corner",         "A", sketch_A6),
    ("B1_rotation",            "B", sketch_B1),
    ("B2_upside_down",         "B", sketch_B2),
    ("B3_scale_anisotropic",   "B", sketch_B3),
    ("B4_landmark_jitter",     "B", sketch_B4),
    ("B5_shear",               "B", sketch_B5),
    ("B6_translate_rotate",    "B", sketch_B6),
    ("B7_diagonal_street",     "B", sketch_B7),
    ("B8_shop_spacing",        "B", sketch_B8),
    # Combinations are appended so the single-aspect sketches keep their seeds.
    ("A7_rcc_de9im",           "A", sketch_A7),
    ("A8_block_connectedness", "A", sketch_A8),
    ("A9_block_rcc",           "A", sketch_A9),
    ("A10_all_qa_errors",      "A", sketch_A10),
    ("B9_jitter_shear",        "B", sketch_B9),
    ("B10_diagonal_spacing",   "B", sketch_B10),
    ("B11_scale_rotate",       "B", sketch_B11),
    ("D1_rcc_rotation",        "D", sketch_D1),
    ("D2_opra_spacing",        "D", sketch_D2),
    ("D3_block_upside_down",   "D", sketch_D3),
    ("D4_connect_jitter",      "D", sketch_D4),
    ("D5_shop_other_segment",  "D", sketch_D5),
]

# Render seed (font, ink, wobble) per sketch, fixed to its original position
# so removing or replacing a sketch does not redraw the others. A9 and D3
# keep the seeds of the sketches they replaced; new sketches go at the end.
SEED_SLOT = {
    "C0_control": 1, "A2_wrong_block": 3, "A3_connectedness": 4,
    "A4_rcc_park_outline": 5, "A5_de9im_contact": 6, "A6_opra_corner": 7,
    "B1_rotation": 8, "B2_upside_down": 9, "B3_scale_anisotropic": 10,
    "B4_landmark_jitter": 11, "B5_shear": 12, "B6_translate_rotate": 13,
    "B7_diagonal_street": 14, "B8_shop_spacing": 15, "A7_rcc_de9im": 16,
    "A8_block_connectedness": 17, "A9_block_rcc": 18, "A10_all_qa_errors": 19,
    "B9_jitter_shear": 20, "B10_diagonal_spacing": 21, "B11_scale_rotate": 22,
    "D1_rcc_rotation": 23, "D2_opra_spacing": 24, "D3_block_upside_down": 25,
    "D4_connect_jitter": 26, "D5_shop_other_segment": 27,
}

# ---------------------------------------------------------------------------
# EXPECTED OUTCOMES (verified with check_discriminator_sketchmaps.py)
# ---------------------------------------------------------------------------
QA_MEASURES = ["RCC", "DE9IM", "OPRA", "Connectedness", "LeftRight",
               "LinearOrdering"]
GMDA_ASPECTS = ["CanOrg", "CanAcc", "ScaBias", "DistAcc", "RotBias", "AngAcc"]

ALL = set(GMDA_ASPECTS)
ROT = {"CanOrg", "CanAcc", "RotBias", "AngAcc"}
# (QA measures, landmark GMDA aspects, junction GMDA aspects) that differ from
# the control. Rotating a building grows its axis-aligned bounding box, so
# landmark DistAcc/ScaBias move under rotation; junctions are points and don't.
# Theoretical expectations: what each sketch SHOULD detect by the method
# definitions. Linear Ordering and Left/Right compare the landmarks selected
# on the base map (within the route buffer) with their aligned sketch
# landmarks, so moving a landmark without changing its order, side or
# street segment changes neither.
EXPECTED = {
    "C0_control":           (set(), set(), set()),
    "A2_wrong_block":       ({"LeftRight"}, set(), set()),
    "A3_connectedness":     ({"Connectedness", "OPRA"}, set(), set()),
    "A4_rcc_park_outline":  ({"RCC"}, set(), set()),
    "A5_de9im_contact":     ({"DE9IM"}, set(), set()),
    "A6_opra_corner":       ({"OPRA"}, set(), set()),
    "B1_rotation":          (set(), ALL, ROT),
    "B2_upside_down":       (set(), ROT | {"DistAcc"}, ROT | {"DistAcc"}),
    "B3_scale_anisotropic": (set(),
                             {"ScaBias", "DistAcc", "RotBias", "AngAcc"},
                             {"ScaBias", "DistAcc", "RotBias", "AngAcc"}),
    "B4_landmark_jitter":   (set(), ALL, set()),
    "B5_shear":             (set(), ALL, ALL),
    "B6_translate_rotate":  (set(), ALL, ROT),
    "B7_diagonal_street":   (set(), ALL, ALL),
    "B8_shop_spacing":      (set(), ALL, set()),
    "A7_rcc_de9im":         ({"RCC", "DE9IM"}, set(), set()),
    "A8_block_connectedness": ({"LeftRight", "Connectedness", "OPRA"}, set(), set()),
    "A9_block_rcc":         ({"LeftRight", "RCC"}, set(), set()),
    "A10_all_qa_errors":    ({"RCC", "DE9IM", "OPRA", "Connectedness", "LeftRight"},
                             set(), set()),
    "B9_jitter_shear":      (set(), ALL, ALL),
    "B10_diagonal_spacing": (set(), ALL, ALL),
    "B11_scale_rotate":     (set(), ALL, ALL),
    "D1_rcc_rotation":      ({"RCC"}, ALL, ROT),
    "D2_opra_spacing":      ({"OPRA"}, ALL, set()),
    "D3_block_upside_down": ({"LeftRight"}, ROT | {"DistAcc"}, ROT | {"DistAcc"}),
    "D4_connect_jitter":    ({"Connectedness", "OPRA"}, ALL, set()),
    "D5_shop_other_segment": ({"LinearOrdering"}, ALL, set()),
}

# QA detections currently emitted by the backend that are NOT expected to
# be real signals about the sketch's geometry. The checker treats these
# as a documented backend quirk rather than a classification failure, so
# the theoretical group labels stay intact.
KNOWN_BACKEND_QA_NOISE = {}   # none since Left/Right uses the base map selection


# ---------------------------------------------------------------------------
# GEOJSON OUTPUT (SketchMapia editor conventions)
# ---------------------------------------------------------------------------
def _feature(props, coords, line):
    if line:
        geom = {"type": "LineString", "coordinates": [list(p) for p in coords]}
    else:
        geom = {"type": "Polygon",
                "coordinates": [[list(p) for p in coords] + [list(coords[0])]]}
    return {"type": "Feature", "properties": props, "geometry": geom}


def _cell_items(cell):
    for k, c in cell["streets"].items():
        yield k, c, True
    yield "park", cell["park"], False
    for k, c in cell["landmarks"].items():
        yield k, c, False


def _route_seq(k):
    """Position along the route (1, 2, ...) for a route piece, else None.
    Pieces are keyed west to east ('s_M#0' is the westernmost), and the
    sketch copies the base order, as alignment does in the app."""
    if _base_key(k) not in ROUTE_KEYS:
        return None
    return int(k.split("#", 1)[1]) + 1 if "#" in k else 1


def base_feature_collection():
    feats = []
    for k, coords, line in _cell_items(base_cell()):
        feats.append(_feature({
            "id": BASE_ID[k], "RouteSeqOrder": _route_seq(k),
            "isRoute": "Yes" if _base_key(k) in ROUTE_KEYS else None,
            "feat_type": ("park" if k == "park"
                          else ("Landmark" if not line else None)),
            "selected": False, "aligned": False,
            "otype": "Line" if line else "Polygon"}, coords, line))
    return {"type": "FeatureCollection", "features": feats}


def sketch_feature_collection(cell):
    feats, order = [], []
    for sid, (k, coords, line) in enumerate(_cell_items(cell)):
        is_route = _base_key(k) in ROUTE_KEYS
        feats.append(_feature({
            "id": sid, "sid": f"S{sid}",
            "SketchRouteSeqOrder": _route_seq(k),
            "isRoute": "Yes" if is_route else None,
            "selected": False, "aligned": True,
            "feat_type": ("park" if k == "park"
                          else ("Landmark" if not line else None)),
            "otype": "Line" if line else "Polygon"}, coords, line))
        order.append((f"S{sid}", k))
    return {"type": "FeatureCollection", "features": feats}, order


def alignment_block(order):
    out = {}
    for i, (sid, k) in enumerate(order, start=1):
        out[str(i)] = {"BaseAlign": {"0": [BASE_ID[k]]},
                       "SketchAlign": {"0": [sid]},
                       "genType": "No generalization",
                       "degreeOfGeneralization": 0.0}
    out["checkAlignnum"] = len(order)
    return out


# ---------------------------------------------------------------------------
# RENDERING
# ---------------------------------------------------------------------------
def new_axes(bg):
    fig = plt.figure(figsize=(W * PX / DPI, H * PX / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor(bg)
    ax.add_patch(plt.Rectangle((0, 0), W, H, facecolor=bg, zorder=0))
    return fig, ax


def densify(pts, step=5.0, closed=False):
    pts = [tuple(p) for p in pts]
    if closed:
        pts = pts + [pts[0]]
    out = [np.array(pts[0], float)]
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.array(a, float), np.array(b, float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    return np.array(out)


def wobble(pts, rng, amp, closed=False):
    """Hand tremor: smooth sideways displacement; open lines keep their end
    points so strokes still meet at junctions."""
    p = np.asarray(pts, float)
    if amp <= 0 or len(p) < 3:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = max(s[-1], 1e-9)
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    off = np.zeros(len(p))
    if closed:
        for k in (1, 2, 3):
            off += rng.uniform(0.3, 0.6) * np.sin(
                2 * math.pi * k * s / L + rng.uniform(0, 6.28))
    else:
        for lam in (rng.uniform(45, 80), rng.uniform(90, 170)):
            off += rng.uniform(0.4, 0.7) * np.sin(
                2 * math.pi * s / lam + rng.uniform(0, 6.28))
        off *= np.clip(np.minimum(s, L - s) / 14.0, 0, 1)
    return p + nrm * (amp * off)[:, None]


def end_dirs(line):
    k = min(3, len(line) - 1)
    d0 = line[0] - line[k]
    d1 = line[-1] - line[-1 - k]
    return d0 / max(np.linalg.norm(d0), 1e-9), d1 / max(np.linalg.norm(d1), 1e-9)


def dead_ends(streets):
    """Street ends that touch no other street."""
    out = {}
    for k, coords in streets.items():
        others = [c for j, c in streets.items() if j != k]
        loop = tuple(coords[0]) == tuple(coords[-1])     # a closed ring joins itself
        for idx in (0, -1):
            p = coords[idx]
            if loop:
                out[(k, idx)] = False
                continue
            joined = any(p in c or any(_on_segment(p, a, b)
                                       for a, b in zip(c[:-1], c[1:]))
                         for c in others)
            out[(k, idx)] = not joined
    return out


def draw_roads(ax, lines, ends, road_w, edge_w, edge_col, fill_col, bg):
    for l in lines:
        ax.plot(l[:, 0], l[:, 1], color=edge_col, lw=road_w * U2PT,
                solid_capstyle="round", solid_joinstyle="round", zorder=2)
    for p, d in ends:
        a, b = p + d * 0.2, p + d * (road_w / 2 + 2)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=bg,
                lw=(road_w + 3) * U2PT, solid_capstyle="butt", zorder=2.1)
    for l in lines:
        ax.plot(l[:, 0], l[:, 1], color=fill_col,
                lw=(road_w - 2 * edge_w) * U2PT, solid_capstyle="round",
                solid_joinstyle="round", zorder=2.2)
    for p, d in ends:
        a, b = p + d * 0.2, p + d * (road_w / 2 + 2)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=bg,
                lw=(road_w - 2 * edge_w - 0.4) * U2PT,
                solid_capstyle="butt", zorder=2.3)


def _mid_and_angle(line):
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    i = int(np.searchsorted(s, s[-1] / 2))
    i = min(max(i, 2), len(line) - 3)
    d = line[i + 2] - line[i - 2]
    ang = math.degrees(math.atan2(d[1], d[0]))
    if ang > 90:
        ang -= 180
    if ang <= -90:
        ang += 180
    return line[i], ang


def render_map(cell, path, title=None, seed=0, clean=False):
    """clean=True draws the base map: straight lines, a plain font, filled
    buildings. Otherwise a hand-drawn sketch: wobble on every line and ring,
    a handwritten font, a single ink colour."""
    streets, landmarks, park = cell["streets"], cell["landmarks"], cell["park"]
    rng = np.random.default_rng(seed)
    if clean:
        fp = fm.FontProperties(family="DejaVu Sans")
        fscale, ink, pen, road_w, amp = 0.8, "#6b6b6b", 1.0, 16.0, 0.0
        bg, road_fill, bld_fill, bld_edge = "#f4f1ea", "#ffffff", "#e3d3b8", "#8a7556"
        text_col, park_fill, park_edge = "#333333", "#c8e0b0", "#6f9a4c"
    else:
        fname = FONT_FILES[int(rng.integers(len(FONT_FILES)))]
        fp = fm.FontProperties(fname=os.path.join(FONTS_DIR, fname))
        fscale = FONT_SCALE[fname]
        ink = INKS[int(rng.integers(len(INKS)))]
        pen = float(rng.uniform(1.25, 1.7))
        road_w = float(rng.uniform(15.5, 17.5))
        amp = float(rng.uniform(1.4, 2.3))
        bg, road_fill, bld_fill, bld_edge = "white", "white", "white", ink
        text_col, park_fill, park_edge = ink, "#d7e4c7", "#4e7030"

    fig, ax = new_axes(bg)

    park_line = wobble(densify(park, closed=True), rng, amp * 0.8, closed=True)
    ax.fill(park_line[:, 0], park_line[:, 1], facecolor=park_fill,
            edgecolor=park_edge, lw=pen * U2PT, joinstyle="round", zorder=1)
    px = sum(p[0] for p in park) / len(park)
    py = max(p[1] for p in park) - 18
    ax.text(px, py, "Park", fontproperties=fp, fontsize=10 * fscale,
            rotation=0 if clean else float(rng.uniform(-3, 3)),
            ha="center", va="center", color="#355722", zorder=6)

    ends = dead_ends(streets)
    lines, caps, by_key = [], [], {}
    for k, coords in streets.items():
        line = wobble(densify(coords), rng, amp)
        lines.append(line)
        d0, d1 = end_dirs(line)
        if ends[(k, 0)]:
            caps.append((line[0], d0))
        if ends[(k, -1)]:
            caps.append((line[-1], d1))
        by_key[k] = line
    draw_roads(ax, lines, caps, road_w, pen, ink, road_fill, bg)

    # Direction of travel along the route, in drawing order.
    for k in [k for k in by_key if _base_key(k) in ROUTE_KEYS]:
        line = by_key[k]
        seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        for f in (0.15, 0.32, 0.68, 0.85):
            i = min(int(np.searchsorted(s, f * s[-1])), len(line) - 2)
            p, d = line[i], line[i + 1] - line[i]
            d = d / max(np.linalg.norm(d), 1e-9)
            n = np.array([-d[1], d[0]])
            tri = [p + d * 5, p - d * 4 + n * 4, p - d * 4 - n * 4]
            ax.add_patch(plt.Polygon(tri, closed=True, color="#c0392b", zorder=3))

    labelled = set()
    for k, line in by_key.items():
        bk = _base_key(k)
        if bk in labelled:
            continue
        labelled.add(bk)
        p, ang = _mid_and_angle(line)
        ax.text(p[0], p[1], STREET_NAMES.get(bk, k), fontproperties=fp,
                fontsize=(road_w - 2 * pen) * U2PT * 0.78 * fscale,
                rotation=ang + (0 if clean else float(rng.uniform(-1.5, 1.5))),
                rotation_mode="anchor", ha="center", va="center",
                color=text_col, zorder=4)

    for k, ring in landmarks.items():
        r = wobble(densify(ring, closed=True), rng, amp * 0.8, closed=True)
        ax.fill(r[:, 0], r[:, 1], facecolor=bld_fill, edgecolor=bld_edge,
                lw=pen * U2PT, joinstyle="round", zorder=5)
        cx = sum(p[0] for p in ring) / len(ring)
        cy = sum(p[1] for p in ring) / len(ring)
        ax.text(cx, cy, LANDMARK_NAMES[k], fontproperties=fp,
                fontsize=8.5 * fscale,
                rotation=0 if clean else float(rng.uniform(-4, 4)),
                ha="center", va="center", color=text_col, zorder=6)

    if title:
        ax.text(W / 2, H - 6, title, fontproperties=fp, fontsize=9 * fscale,
                ha="center", va="top", color="#333", zorder=10)

    fig.savefig(path, dpi=DPI, facecolor=bg)
    plt.close(fig)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)

    render_map(base_cell(), os.path.join(OUT, "basemap.png"), clean=True)
    with open(os.path.join(OUT, "basemap.png.geojson"), "w", encoding="utf-8") as fh:
        json.dump(base_feature_collection(), fh, indent=2)

    alignment, rows = {}, []
    for i, (name, group, fn) in enumerate(SKETCHES, start=1):
        cell = fn()
        render_map(cell, os.path.join(OUT, f"{name}.png"), seed=100 + SEED_SLOT[name])
        fc, order = sketch_feature_collection(cell)
        with open(os.path.join(OUT, f"{name}.png.geojson"), "w", encoding="utf-8") as fh:
            json.dump(fc, fh, indent=2)
        alignment[f"{name}.png"] = alignment_block(order)

        qa_fail, gmda_fail, junc_fail = EXPECTED[name]
        row = {"sketch": name, "group": group,
               "winner": {"A": "QA", "B": "GMDA", "C": "none",
                          "D": "both"}[group]}
        for m in QA_MEASURES:
            row[f"QA_{m}"] = "detects" if m in qa_fail else "same"
        for a in GMDA_ASPECTS:
            row[f"GMDA_{a}"] = "detects" if a in gmda_fail else "same"
        for a in GMDA_ASPECTS:
            row[f"Junction_{a}"] = "detects" if a in junc_fail else "same"
        rows.append(row)

    with open(os.path.join(OUT, "alignment.json"), "w", encoding="utf-8") as fh:
        json.dump(alignment, fh, indent=2)
    with open(os.path.join(OUT, "answer_key.csv"), "w", encoding="utf-8",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(README)
    print(f"wrote {len(SKETCHES)} sketches + base map to {OUT}")


README = """# Discriminator sketch maps: Qualitative Accuracy vs. GMDA

One base map (streets, 1 park, 6 landmarks) and 26 sketch maps classified
by what the two measures *should* detect by definition:
9 where SketchMapia's Qualitative Accuracy (QA) detects the error and GMDA
cannot (5 single errors, 4 combinations), 11 where GMDA detects the
distortion and QA cannot (8 single, 3 combinations), 5 where both detect,
and 1 control. The generator writes streets already split at every
junction (the SketchMapia drawing convention) so OPRA fires at T-junctions
as it does in the real app. Every sketch has been run through the real
pipeline (generalizations -> project.js post-processing -> accuracy,
landmark GMDA and junction GMDA); the measured values are in
`verified_results.csv`.

## Criteria (theoretical)

* **Group A (QA wins):** at least one QA measure differs from the control
  *by construction*, while every landmark bounding box and every junction
  point stays put, so landmark GMDA and junction GMDA cannot see the
  difference.
* **Group B (GMDA wins):** every QA relation is preserved by construction
  (contacts, sides, orders, OPRA bins all stable), while the metric
  distortion moves bounding boxes and/or junctions, so GMDA sees it. The
  diagonal First Ln sketch (B7) sits here on purpose: the slope is set
  so the OPRA chord-angle shift at both the Main St and North St
  junctions stays inside the original bin (left_of / right_of each cover
  a 44 deg window, and the shift is ~14 deg).
* **Group D (both detect):** one A-type error combined with one B-type
  distortion, plus D5, where one change is both (a shop moved past a
  junction). A contrast set: neither method alone tells the whole story.

## Route measures: Linear Ordering and Left/Right

Linear Ordering follows Jan, Schwering, Schultz and Chipofya (2014),
section 4.2.4. The route is a time line: its segments are chained in route
order (`RouteSeqOrder` on the base map, `SketchRouteSeqOrder` on the
sketch), each an interval from its start to its end junction; the
geometry is not merged. Landmarks are projected perpendicularly onto the
route and may start before or end after it. Relations are landmark -
landmark and street segment - landmark (segment - segment is left out:
connectedness covers which segments meet, and their order is the route
order). Each pair gets an Allen relation, scored on the paper's coarse
relations: before (<, m), after (>, mi), overlap (=, o, d, s, f and
inverses).

Both route measures select their landmarks on the BASE map: landmarks
within 40 map units (`ROUTE_LANDMARK_BUFFER` in
`accuracy/qualifier/route_settings.py`) of the route (Linear Ordering) or of
a route segment (Left/Right). The sketch is compared on the landmarks
aligned to that selection, however far from the route they were drawn.
Both maps are therefore compared on the same objects; missing or extra
landmarks are left to completeness. In this base map the three shops are
selected; the park (60 units away) is not.

Because the sketch copies its route order from the base map, the route
cannot run backwards in the app; the earlier sketch A1 (route drawn in
reverse) was removed. A9 and D3, which built on it, now combine A2 instead.

## Prefer the per-measure QA scores over recall/precision

The app's headline QA numbers (`QualitativeAccuracy_Recall`,
`QualitativeAccuracy_Precision`) pool every measure that ran
(`accuracy/microservice/views.py`). With ~270 relations, the single
relation A4 (RCC 20/21) or A5 (DE9IM 104/105) breaks gives 0.9963. The service now rounds to 4 decimals; at 2 decimals
(older builds) this showed as `1 1`. The detection is clearest in the
per-measure columns (`QualitativeAccuracy_BuildingTopology(RCC8)` = 95.24,
`QualitativeAccuracy_StreetBuildingTopology(DE9IM)` = 99.05). The checker
prints the pooled values next to each sketch for reference.

## Why the split works

* **GMDA** compares points: the 8 bounding-box points of each polygon
  (landmark GMDA) or the street junction points (junction GMDA). Distances
  are divided by the largest distance, so a uniform scale or a translation
  is invisible to it. Anything that keeps every bounding box and every
  junction where it was is invisible too.
* **QA** compares categorical relations (RCC between polygons, DE9IM
  street-polygon, OPRA and connectedness between streets, Left/Right and
  Linear Ordering of landmarks along the route). Any rotation, scale or
  shear that keeps contacts, sides and orders keeps every relation.

So the A sketches only reshape streets *between* their junctions, change a
dead end, or reshape the park inside its bounding box. The B sketches distort geometry without changing any relation.

## Group A - QA detects, landmark and junction GMDA identical to the control

| Sketch | What the sketcher drew | QA measures that detect |
|---|---|---|
| A2_wrong_block | between the First Ln and Second Ln junctions Main St detours south around L2, so L2 is in the block north of the route (sample sheet: buildings in a different block) | Left/Right |
| A3_connectedness | East Ave stops short of Main St; that corner is still a junction of Main St and Station Rd (sample sheet) | Streets Connectedness, OPRA |
| A4_rcc_park_outline | park outline drawn around the cafe instead of over it | RCC (Building Topology) |
| A5_de9im_contact | West Ave bows around the kiosk instead of touching it | DE9IM (Street-Building) |
| A6_opra_corner | Mill Ln leaves the North St corner at a shallow angle instead of a steep one | OPRA (Street Orientation) |

## Group B - GMDA detects, every QA relation preserved by construction

| Sketch | Distortion | Landmark GMDA | Junction GMDA |
|---|---|---|---|
| B1_rotation | whole map rotated 20 degrees (shrunk 0.85 to fit) | all six | CanOrg, CanAcc, RotBias, AngAcc |
| B2_upside_down | whole map rotated 180 degrees (sample sheet: CanOrg) | CanOrg, CanAcc, DistAcc, RotBias, AngAcc | same five |
| B3_scale_anisotropic | x squeezed to 0.7 | ScaBias, DistAcc, RotBias, AngAcc | same four |
| B4_landmark_jitter | landmarks nudged inside their blocks | all six (small) | none (streets unchanged) |
| B5_shear | y += 0.1 (x - 425) | all six | all six |
| B6_translate_rotate | +40 east, 8 degrees | all six | CanOrg, CanAcc, RotBias, AngAcc |
| B7_diagonal_street | First Ln, angled in the base, drawn straight (shift within the OPRA bin), church beside it (sample sheet: RotBias) | all six (small) | all six |
| B8_shop_spacing | shops re-spaced along Main St, each staying beside its own street segment; order and side kept (sample sheet: DistAcc) | all six | none (streets unchanged) |

## Combinations

Group A combinations (QA detects, landmark and junction GMDA identical):

| Sketch | Combines | QA measures that detect |
|---|---|---|
| A7_rcc_de9im | A4 + A5 | RCC, DE9IM |
| A8_block_connectedness | A2 + A3 | Left/Right, Streets Connectedness, OPRA |
| A9_block_rcc | A2 + A4 | Left/Right, RCC |
| A10_all_qa_errors | A2 + A3 + A4 + A5 + A6 | all except Linear Ordering |

Group B combinations (GMDA detects, every QA relation preserved):

| Sketch | Combines | Landmark GMDA | Junction GMDA |
|---|---|---|---|
| B9_jitter_shear | B4 (with L3 nudged east, see below) + B5 | all six | all six |
| B10_diagonal_spacing | B7 + B8 | all six | all six |
| B11_scale_rotate | B3 then B1 | all six | all six |

B9 nudges L3 east instead of west: the shear tilts the route, which slides
the park's projection along it westward; with L3 also moved west, the park
no longer contains L3 along the route and Linear Ordering changes.

## Group D - both detect

| Sketch | Combines | QA measures that detect | Landmark GMDA | Junction GMDA |
|---|---|---|---|---|
| D1_rcc_rotation | A4 + B1 | RCC | all six | CanOrg, CanAcc, RotBias, AngAcc |
| D2_opra_spacing | A6 + B8 | OPRA | all six | none |
| D3_block_upside_down | A2 + B2 | Left/Right | CanOrg, CanAcc, DistAcc, RotBias, AngAcc | same five |
| D4_connect_jitter | A3 + B4 | Streets Connectedness, OPRA | all six | none |
| D5_shop_other_segment | shop L2 moved past the First Ln junction onto the segment before it; order among the shops kept | Linear Ordering (segment - landmark) | all six | none |

C0_control is the base map drawn as a sketch: the reference every other
sketch is compared with. Its CanAcc is 0.9624 (landmarks) and 0.9313
(junctions), not 1: GMDA counts point pairs with equal x or y as
non-canonical.

## Things the current QA code does not see (found while building this set)

* **T-junctions depend on drawing order.** Connectedness only recognises a
  T-junction when the street that ends on the other one comes first in the
  feature list. The base map lists such streets first; a real sketch
  drawn in another order reports them as disconnected.
* **OPRA is only evaluated where two streets meet end to end**, and uses
  each street's start-to-end direction. Bends and angles at T-junctions are
  never compared. This is why the B7 diagonal street is invisible to QA
  (the sample sheet expected OPRA to catch it).
* **"Which block a building is in" is not a relation.** It is caught only
  when it changes a side of the route, an order along it, or a contact
  (A2 does it via the route).
* **A pure linear-ordering error cannot be isolated here.** With every
  landmark and every junction fixed, a landmark's place along the route
  only changes if the route doubles back on itself, which a reader sees as
  new junctions. Moving a landmark along the route also moves its bounding
  box, so Linear Ordering errors appear together with GMDA (D5).
* **Disconnecting a street removes a junction** unless the junction has
  three or more streets; junction GMDA then changes. A3 therefore
  disconnects East Ave at a three-way corner.
* **Route landmarks are selected on the base map only** (see "Route
  measures"), so moving a landmark in the sketch never adds or drops
  relations; it can only change them.
* **Uniform scaling is invisible to both methods**, so it is not in the set.

## Files

* `basemap.png`, `basemap.png.geojson` - the base map (clean map style)
* `<sketch>.png`, `<sketch>.png.geojson` - the 26 sketch maps (hand-drawn style)
* `alignment.json` - 1:1 base-to-sketch alignment for every sketch
* `answer_key.csv` - expected "detects"/"same" per QA measure and GMDA aspect
* `verified_results.csv` - measured values (written by the checker)

Regenerate and verify from the repository's `scripts/` folder:

    python make_discriminator_sketchmaps.py [output_dir]
    python check_discriminator_sketchmaps.py [output_dir]

Coordinates are in the SketchMapia editor space: x in [0, 850],
y in [0, 600], y pointing up.
"""


if __name__ == "__main__":
    main()
