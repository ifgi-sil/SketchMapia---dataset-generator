"""Control check for the new base map templates (S, M, L): the schematized
sketch without errors (N0) and the exact copy (N4) must match the base map
on every QA relation, through the real pipeline (generalization, project.js
post-processing, accuracy). Writes scripts/template_check/<name>/.

    python check_templates.py [S M L]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_discriminator_sketchmaps as c          # noqa: E402
import make_sketch_set as ms                        # noqa: E402
import sketch_templates as st                       # noqa: E402

OUT = os.path.join(HERE, "template_check")


def write(tpl, out):
    os.makedirs(out, exist_ok=True)
    json.dump(ms.base_feature_collection(tpl), open(os.path.join(out, "basemap.png.geojson"), "w"))
    ms.render(tpl, ms.build(tpl, [("N0", 0, None)], schematized=False), os.path.join(out, "basemap.png"), clean=True)
    align = {}
    for i, (name, edits) in enumerate({"N0": [("N0", 0, None)], "N4": [("N4", 0, None)]}.items()):
        cell = ms.build(tpl, edits)
        fc, al = ms.sketch_feature_collection(tpl, cell)
        json.dump(fc, open(os.path.join(out, name + ".png.geojson"), "w"))
        align[name + ".png"] = al
        ms.render(tpl, cell, os.path.join(out, name + ".png"), seed=300 + i)
    json.dump(align, open(os.path.join(out, "alignment.json"), "w"))


def main():
    wanted = sys.argv[1:] or ["S", "M", "L"]
    tpls = {k: st.with_schematic(t) for k, t in st.chosen_templates().items() if k in wanted}
    ok = True
    for name, tpl in tpls.items():
        out = os.path.join(OUT, name)
        write(tpl, out)
        res = c.analyse(out)
        for sk in ("N0", "N4"):
            q, _ = res[sk]
            bad = []
            line = []
            for m, (a, b, t) in c.QA_FIELDS.items():
                line.append(f"{m} {q.get(a)}/{q.get(t)}(sk {q.get(b)})")
                if q.get(t) is not None and not (q.get(a) == q.get(b) == q.get(t)):
                    bad.append(m)
            ok &= not bad
            print(f"{name} {sk}: {'OK ' if not bad else 'DIFF ' + ','.join(bad)}  " + "  ".join(line))
    print("all controls match the base map" if ok else "SOME CONTROLS DIFFER")


if __name__ == "__main__":
    main()
