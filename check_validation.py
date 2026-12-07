#!/usr/bin/env python3
"""
Does a generated sketch set pass the app's own validation unchanged?

Before an analysis, SketchMapia's validation service proposes edits to the
drawn streets: snapping street ends that stop within a few units of another
street, and merging streets that only meet end to end (a junction needs more
than two streets). A correctly drawn map gets no proposals. This runs the
service's preview (the same call the app makes) on each base map and every
sketch map and lists any proposal.

usage: python check_validation.py [<set_dir> ...]   (default: sketch_set2/S M L)
exits 1 if any map gets a proposal.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_discriminator_sketchmaps as c                                  # noqa: E402

CODE = """
from microservice.views import validate
for name, d in payload.items():
    data = {'type': d['type'], 'action': 'preview', 'route': '[]'}
    if d['type'] == 'metric':
        data['metricdata'] = json.dumps(d['map'])
    else:
        data['sketchdata'] = json.dumps(d['map'])
        data['alignment'] = json.dumps(d['align'])
    req = RequestFactory().post('/validation/validate/', data)
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            result[name] = json.loads(validate(req).content)['audit']
        except Exception as e:
            result[name] = {'ERROR': repr(e)}
"""


def check(set_dir):
    align = json.load(open(os.path.join(set_dir, "alignment.json")))
    payload = {"basemap": {"type": "metric", "map": json.load(open(os.path.join(set_dir, "basemap.png.geojson")))}}
    for key, block in align.items():
        name = key[:-4]
        payload[name] = {"type": "sketch", "align": block,
                         "map": json.load(open(os.path.join(set_dir, name + ".png.geojson")))}
    res = c.run_service("validation", CODE, payload)
    bad = {n: a for n, a in res.items() if a.get("ERROR") or a.get("snap") or a.get("merge")}
    print(f"== {set_dir}: {len(res) - len(bad)}/{len(res)} maps pass validation unchanged")
    for n, a in list(bad.items())[:10]:
        print("   ", n, json.dumps(a)[:300])
    return not bad


def main():
    dirs = sys.argv[1:] or [os.path.join(HERE, "sketch_set2", s) for s in "SML"]
    ok = all([check(d) for d in dirs])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
