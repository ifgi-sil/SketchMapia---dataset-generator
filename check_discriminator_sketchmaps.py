#!/usr/bin/env python3
"""
Run a discriminator set through the real SketchMapia pipeline and compare the
outcome with answer_key.csv.

  generalizations/requestFME -> the post-processing project.js applies
  (generalizedMapExtract, prepareDataForQualifier, removeMissingFeatures)
  -> accuracy/analyzeQualitative and gmda/compute_gmda

Each service is imported from this repository and run in its own Python
process, so it needs the services' requirements installed locally
(Django, shapely, numpy, scikit-learn) but no running containers.

A measure "detects" when the sketch differs from the C0 control:
  QA:   any base relation not matched, or a different relation count
  GMDA: |value - control| > 0.001 (RotBias: > 0.1 degree)

usage: python check_discriminator_sketchmaps.py [set_dir]
Writes <set_dir>/verified_results.csv and exits 1 on any mismatch.
"""
import csv
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import MICROSERVICES as REPO                                    # noqa: E402
SET_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "discriminator_set")

# QA detections the backend emits that are not real signals of the sketch's
# geometry. qualify_LeftRight iterates each isRoute segment independently;
# with streets split at junctions (the SketchMapia convention) that means
# any geometric perturbation of a landmark near a route-piece boundary
# flips which piece it pairs with, which the checker sees as "LeftRight
# detects". The theoretical classification ignores these.
KNOWN_BACKEND_QA_NOISE = {}   # none since Left/Right uses the base map selection

QA_FIELDS = {   # name: (matched, sketch total, base total)
    "RCC": ("correctRCC11Relations", "totalRCC11Relations", "totalRCC11Relations_mm"),
    "DE9IM": ("matched_DE9IM_rels", "total_DE9IM_rels_sm", "total_DE9IM_rels_mm"),
    "OPRA": ("matched_opra_rels", "total_opra_rels_sm", "total_opra_rels_mm"),
    "Connectedness": ("matched_streetTop_rels", "total_streetTop_rels_sm",
                      "total_streetTop_rels_mm"),
    "LeftRight": ("matched_LR_rels", "total_LR_rels_sm", "total_LR_rels_mm"),
    "LinearOrdering": ("matched_LO_rels", "total_LO_rels_sm", "total_lO_rels_mm"),
}
GMDA_ASPECTS = ["CanOrg", "CanAcc", "ScaBias", "DistAcc", "RotBias", "AngAcc"]

GEN_CODE = """
from microservice.views import requestFME
import tempfile, pathlib
for name, d in payload.items():
    req = RequestFactory().post('/generalizations/requestFME/', {
        'basedata': json.dumps(d['base']), 'sketchdata': json.dumps(d['sketch']),
        'aligndata': json.dumps(d['align']), 'sketchmapName': json.dumps(name)})
    with tempfile.TemporaryDirectory() as t, contextlib.chdir(t), \\
         contextlib.redirect_stdout(io.StringIO()):
        pathlib.Path('generalizedMap').mkdir()
        resp = requestFME(req)
    result[name] = resp.content.decode()
"""
QA_CODE = """
from microservice.views import analyzeQualitative
for name, d in payload.items():
    req = RequestFactory().post('/accuracy/analyzeQualitative/', {
        'sketchFileName': name, 'metricFileName': 'base',
        'sketchdata': json.dumps(d['sketch']), 'metricdata': json.dumps(d['metric'])})
    with contextlib.redirect_stdout(io.StringIO()):
        resp = analyzeQualitative(req)
    result[name] = json.loads(resp.content)
"""
GMDA_CODE = """
from microservice.views import compute_gmda, compute_JunctionGMDA
for name, d in payload.items():
    with contextlib.redirect_stdout(io.StringIO()):
        j = compute_JunctionGMDA(d['base'], d['sketch'])
        result[name] = {'landmark': compute_gmda(d['base'], d['sketch']),
                        'junction': {k: v for k, v in j.items()
                                     if not k.endswith('Junctions')}}
"""


def run_service(service, code, payload):
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
        with open(inp, "w") as fh:
            json.dump(payload, fh)
        prog = f"""
import sys, os, json, io, contextlib
sys.path.insert(0, {os.path.join(REPO, service)!r})
sys.path.insert(0, {REPO!r})
os.environ['DJANGO_SETTINGS_MODULE'] = {service + '.settings'!r}
import django; django.setup()
from django.test import RequestFactory
payload = json.load(open({inp!r}))
result = {{}}
{code}
json.dump(result, open({out!r}, 'w'))
"""
        r = subprocess.run([sys.executable, "-c", prog],
                           cwd=os.path.join(REPO, service),
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{service} failed:\n{r.stderr[-3000:]}")
        with open(out) as fh:
            return json.load(fh)


def js_postprocess(resp_text):
    """Python port of what project.js does between requestFME and QA/GMDA."""
    whole = json.loads(resp_text)
    sketch, base, rnd = [], [], 110111
    for f in whole["features"]:
        p = f["properties"]
        if p.get("mapType") == "Sketch":
            if p.get("groupID"):
                p["id"] = "G" + re.sub(r"\D", "", str(p["groupID"]))
            elif p.get("id") is not None:
                p["id"] = str(p["id"])
            sketch.append(f)
            continue
        if p.get("missing"):
            p["id"] = rnd
        sa = p.get("SketchAlign")
        if sa:
            vals = sa.values() if isinstance(sa, dict) else [sa]
            flat = ",".join(",".join(map(str, v)) if isinstance(v, list) else str(v)
                            for v in vals)
            p["id"] = re.sub(r"\D", "", flat)
        base.append(f)
        rnd += 1

    def keep(f):
        p = f["properties"]
        return not (p.get("aligned") is False or p.get("missing") is True
                    or p.get("group") is True)
    fc = lambda feats: {"type": "FeatureCollection", "features": feats}
    qa_sketch = [f for f in sketch if f["properties"].get("aligned") is True and keep(f)]
    qa_metric = [f for f in base if keep(f)]
    return fc(qa_sketch), fc(qa_metric), fc(base), fc(sketch)


def analyse(set_dir):
    base = json.load(open(os.path.join(set_dir, "basemap.png.geojson")))
    align = json.load(open(os.path.join(set_dir, "alignment.json")))
    for f in base["features"]:
        f["properties"]["aligned"] = True     # what restoreBaseAlignment does
    gen_in = {}
    for key, block in align.items():
        name = key[:-4]
        sk = json.load(open(os.path.join(set_dir, f"{name}.png.geojson")))
        gen_in[name] = {"base": base, "sketch": sk, "align": block}
    gen = run_service("generalizations", GEN_CODE, gen_in)
    qa_in, gm_in = {}, {}
    for name, text in gen.items():
        sk, mm, gbase, gsk = js_postprocess(text)
        qa_in[name] = {"sketch": sk, "metric": mm}
        gm_in[name] = {"base": gbase, "sketch": gsk}
    qa = run_service("accuracy", QA_CODE, qa_in)
    gm = run_service("gmda", GMDA_CODE, gm_in)
    return {n: (qa[n]["qualitative_results"], gm[n]) for n in gen}


def main():
    res = analyse(SET_DIR)
    if "C0_control" not in res:
        sys.exit("the set needs a C0_control sketch")
    _, ctrl = res["C0_control"]
    with open(os.path.join(SET_DIR, "answer_key.csv"), encoding="utf-8") as fh:
        key = {r["sketch"]: r for r in csv.DictReader(fh)}

    rows, mismatches = [], []
    for name in key:
        q, g = res[name]
        row = {"sketch": name, "QA_recall": q.get("recall"),
               "QA_precision": q.get("precision")}
        for m, (ok, tot_sm, tot_mm) in QA_FIELDS.items():
            matched, sm, mm = q.get(ok), q.get(tot_sm), q.get(tot_mm)
            det = None if mm is None else (matched != mm or sm != mm)
            row[f"QA_{m}"] = f"{matched}/{mm}"
            row[f"QA_{m}_verdict"] = "skipped" if det is None else ("detects" if det else "same")
        for prefix, part in (("GMDA", "landmark"), ("Junction", "junction")):
            got, ref = g[part], ctrl[part]
            if "ERROR" in got:
                mismatches.append(f"{name}: {prefix} error {got['ERROR']}")
            for a in GMDA_ASPECTS:
                tol = 0.1 if a == "RotBias" else 0.001
                val = got.get(a)
                det = val is None or abs(val - ref[a]) > tol
                row[f"{prefix}_{a}"] = val
                row[f"{prefix}_{a}_verdict"] = "detects" if det else "same"
            row[f"{prefix}_nDL"] = got.get("nDL")
        rows.append(row)

        group = key[name]["group"]
        noise = KNOWN_BACKEND_QA_NOISE.get(name, set())
        qa_any = any(row[f"QA_{m}_verdict"] == "detects"
                     for m in QA_FIELDS if m not in noise)
        gm_any = any(row[f"{p}_{a}_verdict"] == "detects"
                     for p in ("GMDA", "Junction") for a in GMDA_ASPECTS)
        if group == "A" and (not qa_any or gm_any):
            mismatches.append(f"{name}: group A needs QA to detect and no GMDA "
                              f"(landmark or junction) change")
        if group == "B" and (qa_any or not gm_any):
            mismatches.append(f"{name}: group B needs a GMDA change and no QA change")
        if group == "C" and (qa_any or gm_any):
            mismatches.append(f"{name}: control differs from itself")
        if group == "D" and (not qa_any or not gm_any):
            mismatches.append(f"{name}: group D needs BOTH a QA change and a "
                              f"GMDA change")
        for col, want in key[name].items():
            if col.startswith(("QA_", "GMDA_", "Junction_")):
                got = row[f"{col}_verdict"]
                if got != want:
                    measure = col.split("_", 1)[1]
                    if col.startswith("QA_") and measure in noise:
                        continue   # known backend LeftRight noise, not a real mismatch
                    mismatches.append(f"{name}: {col} expected {want}, got {got}"
                                      f" ({row[col]})")

    with open(os.path.join(SET_DIR, "verified_results.csv"), "w", encoding="utf-8",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for p, part in (("landmark", "landmark"), ("junction", "junction")):
        print(f"control {p} GMDA: " + ", ".join(f"{a}={ctrl[part][a]}"
                                                 for a in GMDA_ASPECTS + ["nDL"]))
    for r in rows:
        qa = [m for m in QA_FIELDS if r[f"QA_{m}_verdict"] == "detects"]
        gm = [a for a in GMDA_ASPECTS if r[f"GMDA_{a}_verdict"] == "detects"]
        jn = [a for a in GMDA_ASPECTS if r[f"Junction_{a}_verdict"] == "detects"]
        print(f"{r['sketch']:22s} R/P {r['QA_recall']}/{r['QA_precision']} "
              f"QA: {', '.join(qa) or '-':32s} "
              f"landmark: {', '.join(gm) or '-':45s} junction: {', '.join(jn) or '-'}"
              f" (nDL {r['Junction_nDL']})")
    if mismatches:
        print("\nMISMATCHES")
        print("\n".join(mismatches))
        sys.exit(1)
    print("\nall sketches match answer_key.csv")


if __name__ == "__main__":
    main()
