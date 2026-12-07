#!/usr/bin/env python3
"""
Run a generated sketch set (make_sketch_set.py) through the real pipeline
and compare every sketch map with its answer key.

  generalizations/requestFME -> project.js post-processing -> accuracy
  (QA) and gmda (landmark and junction GMDA), as check_discriminator_sketchmaps

A QA measure "detects" when the sketch differs from the control (N0) on it:
any base relation not matched, or a different relation count. Landmark /
junction GMDA "changes" when any aspect differs from the control by more
than the set's tolerance (gmda_tolerance.json in the set; without one
0.001, RotBias 0.1 degree). For the interacting-errors group the answer key's
expected_* columns hold what the combination really changes (intended_*
holds what its parts would change if they were separable).

usage: python check_sketch_set.py <set_dir> [<set_dir> ...]
Writes <set_dir>/results.csv per base map and exits 1 on any mismatch.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_discriminator_sketchmaps as c

ASPECTS = c.GMDA_ASPECTS


def check(set_dir):
    with open(os.path.join(set_dir, "answer_key.csv"), encoding="utf-8") as fh:
        key = list(csv.DictReader(fh))
    res = c.analyse(set_dir)
    # tolerances for "GMDA changes": the set's own (sketch_set2 writes them),
    # else the original 0.001 / RotBias 0.1 deg
    tol = {"landmark": {"default": 0.001, "RotBias": 0.1}, "junction": {"default": 0.001, "RotBias": 0.1}}
    tf = os.path.join(set_dir, "gmda_tolerance.json")
    if os.path.exists(tf):
        import json
        tol = json.load(open(tf))
    control = next(r["sketch"] for r in key if r["edits"] == "N0")
    _, ctrl = res[control]
    rows, bad = [], []
    for k in key:
        name = k["sketch"]
        q, gm = res[name]
        row = dict(k)
        detected = []
        for m, (ok, sm, mm) in c.QA_FIELDS.items():
            row[f"QA_{m}_matched"], row[f"QA_{m}_base"], row[f"QA_{m}_sketch"] = q.get(ok), q.get(mm), q.get(sm)
            if q.get(mm) is not None and (q.get(ok) != q.get(mm) or q.get(sm) != q.get(mm)):
                detected.append(m)
        row["QA_recall"], row["QA_precision"] = q.get("recall"), q.get("precision")
        changed = {}
        for part, label in (("landmark", "landmark_GMDA"), ("junction", "junction_GMDA")):
            for a in ASPECTS:
                row[f"{label}_{a}"] = gm[part].get(a)
            t = tol[part]
            changed[part] = any(
                gm[part].get(a) is None or abs(gm[part][a] - ctrl[part][a]) > t.get(a, t["default"])
                for a in ASPECTS)
        row["detected_QA"] = " ".join(sorted(detected))
        row["detected_landmark_GMDA"] = "changes" if changed["landmark"] else "same"
        row["detected_junction_GMDA"] = "changes" if changed["junction"] else "same"
        gm_any = changed["landmark"] or changed["junction"]
        row["detected_class"] = {(False, False): "none", (True, False): "QA", (False, True): "GMDA",
                                 (True, True): "both"}[(bool(detected), gm_any)]
        ok = (row["detected_QA"] == k["expected_QA"]
              and row["detected_landmark_GMDA"] == k["expected_landmark_GMDA"]
              and row["detected_junction_GMDA"] == k["expected_junction_GMDA"])
        row["match"] = "yes" if ok else "no"
        if not ok:
            bad.append(f"{name}: expected QA [{k['expected_QA']}] landmark {k['expected_landmark_GMDA']} "
                       f"junction {k['expected_junction_GMDA']}; got QA [{row['detected_QA']}] "
                       f"landmark {row['detected_landmark_GMDA']} junction {row['detected_junction_GMDA']}")
        rows.append(row)
    with open(os.path.join(set_dir, "results.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows, bad


def main():
    dirs = sys.argv[1:] or [os.path.join(HERE, "sketch_set", "S")]
    failed = False
    for d in dirs:
        rows, bad = check(d)
        by = {}
        for r in rows:
            key = (r.get("group", "separable"), r["level"], r["class"])
            by.setdefault(key, [0, 0])
            by[key][0] += 1
            by[key][1] += r["match"] == "yes"
        print(f"== {d}: {sum(r['match'] == 'yes' for r in rows)}/{len(rows)} sketch maps as expected")
        for (grp, lvl, cls), (n, ok) in sorted(by.items()):
            print(f"   {grp:11s} level {lvl:5s} {cls:5s} {ok:3d}/{n}")
        for b in bad:
            print("   MISMATCH", b)
        failed |= bool(bad)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
