#!/usr/bin/env python3
"""
Annotated copies of a finished sketch set (sketch_set2/<S|M|L>): each sketch
map with only what was changed highlighted, and a short text below it saying
which relations change.

  highlight   yellow band: lines and outlines that differ from the error-free
              sketch (N0); with a whole-map distortion (rotation, squash,
              shear ...) the comparison is against N0 with the same
              distortion, so only the local errors are highlighted and the
              distortion is named in the text instead
  dashed red  where a changed line or outline ran before the change
  text        the errors put in (answer key), then every relation the real
              pipeline (generalization -> QA) finds different from the base
              map, per measure, and whether landmark / junction GMDA change
              (results.csv of check_sketch_set.py)

The originals are not touched. usage: python annotate_sketch_set.py [S M L]
writes sketch_set2_annotated/<set>/<sketch>.png
"""
import contextlib
import csv
import io
import json
import os
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, HERE)
from paths import MICROSERVICES                                             # noqa: E402
sys.path.insert(0, os.path.join(MICROSERVICES, "accuracy"))
import check_discriminator_sketchmaps as c                                   # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    import make_sketch_set as ms                                            # noqa: E402
    import sketch_set2 as s2                                                # noqa: E402
    import sketch_templates as stp                                          # noqa: E402
    from microservice import inverses as inv                                # noqa: E402

SRC = os.path.join(HERE, "sketch_set2")
OUT = os.path.join(HERE, "sketch_set2_annotated")
# highlights only, at the original size, with the map's GeoJSON: loads in the
# app (which stretches every sketch image to its 850 x 600 frame)
OUT_APP = os.path.join(HERE, "sketch_set2_annotated_app")
W, H, PX = 850, 600, 2                  # map units, 2 px per unit (as rendered)
TOL = 0.6                               # map units: closer than this = unchanged
HIGHLIGHT = (255, 214, 0, 120)
WAS = (214, 40, 40, 230)
MAX_LINES = 14                          # relation lines shown per sketch map

MEASURES = [("RCC8", "RCC8", inv.get_rcc8_inv_rel), ("DE9IM : line_polygon", "DE9IM", inv.get_de9im_inv_rel),
            ("opra", "OPRA", inv.get_opra_inv_rel), ("streetTopology", "Connectedness", inv.get_topStreets_inv_rel),
            ("leftRight", "Left/Right", inv.get_leftRight_inv_rel),
            ("linearOrdering", "Linear Ordering", inv.get_linearOrdering_inv_rel)]
GLOBAL_TEXT = {"G1": "rotated {}°", "G2": "squashed to {}", "G3": "sheared by {}", "N1": "scaled",
               "N2": "moved", "N3": "scaled and moved"}


def font(size):
    import matplotlib
    path = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
    return ImageFont.truetype(path, size)


def px(p):
    return (p[0] * PX, (H - p[1]) * PX)


def geom(f):
    g = f["geometry"]
    if g["type"] == "LineString":
        return LineString(g["coordinates"])
    return Polygon(g["coordinates"][0]).exterior


def parts(g):
    if g.is_empty:
        return []
    if g.geom_type in ("LineString", "LinearRing"):
        return [list(g.coords)]
    return [p for gm in getattr(g, "geoms", []) for p in parts(gm)]


def dashed(draw, pts, color, width=3, on=10, off=7):
    """A dashed polyline in pixels."""
    for a, b in zip(pts[:-1], pts[1:]):
        seg = LineString([a, b])
        d, L = 0.0, seg.length
        while d < L:
            e = min(d + on, L)
            p, q = seg.interpolate(d), seg.interpolate(e)
            draw.line([(p.x, p.y), (q.x, q.y)], fill=color, width=width)
            d = e + off


def by_base(fc, align):
    """Features keyed by the base feature they are aligned to (a sketch map's
    feature order can differ from the control's)."""
    to_base = {v["SketchAlign"]["0"][0]: v["BaseAlign"]["0"][0]
               for k, v in align.items() if k != "checkAlignnum"}
    return {to_base[f["properties"]["sid"]]: f for f in fc["features"] if f["properties"]["sid"] in to_base}


def changed_parts(sketch, ref):
    """(changed pieces of the sketch, where they were in the reference),
    both as point lists in map units; sketch / ref: {base id: feature}.

    Streets are compared as one network: an error that removes a junction
    makes the pieces on either side merge, so piece-by-piece comparison would
    flag whole streets that did not move. Buildings, parks and water are
    compared one by one."""
    from shapely.ops import unary_union
    is_line = lambda f: f["geometry"]["type"] == "LineString"
    net_s = unary_union([geom(f) for f in sketch.values() if is_line(f)])
    net_r = unary_union([geom(f) for f in ref.values() if is_line(f)])
    new = parts(net_s.difference(net_r.buffer(TOL)))
    old = parts(net_r.difference(net_s.buffer(TOL)))
    sketch = {k: f for k, f in sketch.items() if not is_line(f)}
    ref = {k: f for k, f in ref.items() if not is_line(f)}
    for bid in set(sketch) | set(ref):
        a = geom(sketch[bid]) if bid in sketch else None
        b = geom(ref[bid]) if bid in ref else None
        if a is not None and b is not None:
            new += parts(a.difference(b.buffer(TOL)))
            old += parts(b.difference(a.buffer(TOL)))
        elif a is not None:
            new += parts(a)
        else:
            old += parts(b)
    return new, old


def relation_changes(qa, label):
    """[(measure, 'A – B: base rel → sketch rel')] between the base map's and
    the sketch map's QCN (inverse relations taken into account). QCN object
    ids are the generalized map's own; each feature's gen_id ('g.<base id>')
    names the base feature."""
    gid = {}
    for side in ("mmqcn", "smqcn"):
        for f in qa[side].get("features", []):
            gid.setdefault(str(f.get("id")), str(f.get("gen_id") or f.get("id")))
    name = lambda i: label(gid.get(i, i))
    sets = lambda side: {x["relation_set"]: {(str(r["obj 1"]), str(r["obj 2"])): r["relation"]
                                             for r in x.get("constraints", [])}
                         for x in qa[side]["constraint_collection"]}
    mm, sm = sets("mmqcn"), sets("smqcn")
    out = []
    for key, mname, invf in MEASURES:
        a, b = mm.get(key, {}), sm.get(key, {})
        for pair in sorted(set(a) | {p for p in b if p not in a and p[::-1] not in a}, key=str):
            base_rel = a.get(pair)
            sk_rel = b.get(pair)
            if sk_rel is None and pair[::-1] in b:
                sk_rel = invf(b[pair[::-1]])
            if base_rel != sk_rel:
                out.append((mname, f"{name(pair[0])} – {name(pair[1])}: {base_rel or 'none'} → {sk_rel or 'none'}"))
    return out


def run_pipeline(set_dir, names):
    """Full QA responses (both QCNs) of the real pipeline, per sketch map."""
    base = json.load(open(os.path.join(set_dir, "basemap.png.geojson")))
    align = json.load(open(os.path.join(set_dir, "alignment.json")))
    for f in base["features"]:
        f["properties"]["aligned"] = True
    gen_in = {n: {"base": base, "sketch": json.load(open(os.path.join(set_dir, n + ".png.geojson"))),
                  "align": align[n + ".png"]} for n in names}
    gen = c.run_service("generalizations", c.GEN_CODE, gen_in)
    qa_in = {}
    for n, text in gen.items():
        sk, mm, _, _ = c.js_postprocess(text)
        qa_in[n] = {"sketch": sk, "metric": mm}
    return c.run_service("accuracy", c.QA_CODE, qa_in)


def wrap(text, fnt, width, draw):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def annotate(set_name, tpl):
    set_dir, out_dir = os.path.join(SRC, set_name), os.path.join(OUT, set_name)
    os.makedirs(out_dir, exist_ok=True)
    app_dir = os.path.join(OUT_APP, set_name)
    os.makedirs(app_dir, exist_ok=True)
    key =list(csv.DictReader(open(os.path.join(set_dir, "answer_key.csv"), encoding="utf-8")))
    res = {r["sketch"]: r for r in csv.DictReader(open(os.path.join(set_dir, "results.csv"), encoding="utf-8"))}
    names = [r["sketch"] for r in key]
    print(f"== {set_name}: running {len(names)} sketch maps through the pipeline", flush=True)
    qa = run_pipeline(set_dir, names)

    # feature id (as in the QCNs) -> readable name
    ids = ms.base_ids(tpl)
    nm = {**tpl.get("street_names", {}), **tpl.get("landmark_names", {}), **tpl.get("park_names", {}),
          **tpl.get("water_names", {})}

    def label(i):
        i = str(i)
        if i.startswith("g."):
            parts_ = i[2:].split(".")
            if len(parts_) > 1:                      # a group of base features
                return " + ".join(label(p) for p in parts_)
            i = parts_[0]
        k = next((k for k, v in ids.items() if str(v) == i), i)
        # street keys: "<street>|<part cut at a crossing>#<piece between junctions>"
        street, _, piece = k.partition("#")
        root, _, part = street.partition("|")
        base_name = nm.get(street, nm.get(root, root))
        tags = ([f"part {part}"] if part.isdigit() else []) + ([f"piece {int(piece) + 1}"] if piece.isdigit() else [])
        return base_name + (f" ({', '.join(tags)})" if tags else "")

    # the answer key names features by their template keys (e.g. "Bazaar Rd|2"),
    # the map shows the generic names: translate, longest key first
    renames = sorted(((k, v) for k, v in nm.items() if k != v), key=lambda kv: -len(kv[0]))

    def generic(text):
        import re
        for k, v in renames:
            text = re.sub(rf"(?<![\w]){re.escape(k)}(?![\w])", v, text)
        return text

    control = next(r["sketch"] for r in key if r["edits"] == "N0")
    align_all = json.load(open(os.path.join(set_dir, "alignment.json")))
    ctrl = by_base(json.load(open(os.path.join(set_dir, control + ".png.geojson"))), align_all[control + ".png"])
    f_title, f_text, f_small = font(26), font(21), font(19)
    for r in key:
        n = r["sketch"]
        sk = by_base(json.load(open(os.path.join(set_dir, n + ".png.geojson"))), align_all[n + ".png"])
        globs = []
        for g_ in r["globals"].split():
            code, _, val = g_.partition(":")
            globs.append((code, None if val in ("", "None") else float(val) if "." in val else int(val)))
        whole = []
        if r["edits"] == "N4":
            ref, whole = sk, ["drawn with the exact base geometry (no simplification)"]
        elif globs:
            with contextlib.redirect_stdout(io.StringIO()):
                ref = by_base(*ms.sketch_feature_collection(tpl, s2.build2(tpl, [], globs)))
            whole = [GLOBAL_TEXT.get(cd, cd).format(v) for cd, v in globs]
        else:
            ref = ctrl
        new, old = changed_parts(sk, ref)

        img = Image.open(os.path.join(set_dir, n + ".png")).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        for pts in new:
            d.line([px(p) for p in pts], fill=HIGHLIGHT, width=22, joint="curve")
            for p in (pts[0], pts[-1]):
                x, y = px(p)
                d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=HIGHLIGHT)
        for pts in old:
            dashed(d, [px(p) for p in pts], WAS, width=4)
        img = Image.alpha_composite(img, over)
        img.convert("RGB").save(os.path.join(app_dir, n + ".png"))
        shutil.copy2(os.path.join(set_dir, n + ".png.geojson"), app_dir)

        # text below the map
        changes = relation_changes(qa[n], label) if n in qa else []
        rr = res.get(n, {})
        per = {}
        for m, _ in changes:
            per[m] = per.get(m, 0) + 1
        lines = [(f_title, f"{n}   ({r['class']}, group {r.get('group', 'separable')})", (20, 20, 20))]
        errs = generic(r["instances"]) or ("none" if not whole else "")
        if errs:
            lines.append((f_text, "Errors put in: " + errs, (40, 40, 40)))
        if whole:
            lines.append((f_text, "Whole map: " + ", ".join(whole) + " (not highlighted)", (40, 40, 40)))
        qa_line = "QA relations changed: " + (", ".join(f"{m} {k}" for m, k in per.items()) if per else "none")
        qa_line += f"   |   overall QA recall {rr.get('QA_recall', '?')}"
        lines.append((f_text, qa_line, (150, 30, 30) if per else (40, 40, 40)))
        lines.append((f_text, f"Landmark GMDA: {rr.get('detected_landmark_GMDA', '?')}   |   "
                              f"Junction GMDA: {rr.get('detected_junction_GMDA', '?')}", (40, 40, 40)))
        shown = changes[:MAX_LINES]
        for m, t in shown:
            lines.append((f_small, f"   {m}: {t}", (70, 70, 70)))
        if len(changes) > len(shown):
            lines.append((f_small, f"   … and {len(changes) - len(shown)} more relation changes", (70, 70, 70)))
        lines.append((f_small, "Yellow: changed lines and outlines.   Dashed red: where they were before.",
                      (110, 110, 110)))

        probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        wrapped = []
        for fnt, t, col in lines:
            for i, w in enumerate(wrap(t, fnt, img.width - 60 - probe.textlength("      ", font=fnt), probe)):
                wrapped.append((fnt, ("      " if i else "") + w, col))
        hgt = 30 + sum(f.size + 10 for f, _, _ in wrapped) + 20
        canvas = Image.new("RGB", (img.width, img.height + hgt), (255, 255, 255))
        canvas.paste(img.convert("RGB"), (0, 0))
        cd = ImageDraw.Draw(canvas)
        cd.line([(0, img.height), (img.width, img.height)], fill=(180, 180, 180), width=2)
        y = img.height + 30
        for fnt, t, col in wrapped:
            cd.text((30, y), t, font=fnt, fill=col)
            y += fnt.size + 10
        canvas.save(os.path.join(out_dir, n + ".png"))
    print(f"   {len(key)} annotated maps in {out_dir} (app versions in {app_dir})", flush=True)


def main():
    wanted = sys.argv[1:] or ["S", "M", "L"]
    with contextlib.redirect_stdout(io.StringIO()):
        tpls = stp.chosen_templates()
    for name in wanted:
        with contextlib.redirect_stdout(io.StringIO()):
            tpl = stp.with_schematic(tpls[name])
        annotate(name, tpl)


if __name__ == "__main__":
    main()
