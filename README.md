# SketchMapia dataset generator

Makes test sets of sketch maps for SketchMapia. Each sketch map is a copy
of a base map with errors put in on purpose, and comes with an answer key
saying what the errors should change. The sets are used to check whether
SketchMapia's measures (QA and GMDA) pick up the errors they should, and
only those.

There are three base maps: S (small), M (medium) and L (large). Each gets
about 170 sketch maps, 510 in all.

## What you need

- Python 3.12 with `shapely`, `numpy`, `matplotlib`, `Pillow`, `networkx`
  and `Django` (the checks call the services' own code).
- A checkout of
  [SketchMapia-Microservices](https://github.com/ifgi-sil/SketchMapia-Microservices).
  The scripts look for it in a folder next to this one, named
  `SketchMapia-Microservices`. If it is somewhere else, set the
  environment variable `SKETCHMAPIA_MICROSERVICES` to its path
  (see `paths.py`).

## Making a set

```
python sketch_set2.py S M L
```

writes one folder per base map to `sketch_set2/<map>/`:

| File | What it is |
|---|---|
| `basemap.png`, `basemap.png.geojson` | the base map |
| `<sketch>.png`, `<sketch>.png.geojson` | each sketch map |
| `alignment.json` | which sketch feature belongs to which base feature |
| `answer_key.csv` | per sketch map: the errors put in and what they should change |
| `skipped.csv` | planned sketch maps the base map has no room for |
| `gmda_tolerance.json` | how big a GMDA difference counts as a change |
| `log.txt` | what the generator did |

Then:

```
python check_sketch_set.py sketch_set2/S sketch_set2/M sketch_set2/L
python check_validation.py
python annotate_sketch_set.py
```

- `check_sketch_set.py` runs every sketch map through the real
  SketchMapia pipeline (generalization, QA, GMDA), compares the result with
  the answer key and writes `results.csv` next to it.
- `check_validation.py` runs the validation service on every map. A map
  passes only if validation leaves it as it is (no ends snapped, no
  pieces merged).
- `annotate_sketch_set.py` makes the highlighted copies:
  `sketch_set2_annotated/` (changes highlighted, with a text listing the
  errors and the relations they changed) and `sketch_set2_annotated_app/`
  (highlights only, at the original size, with the GeoJSON, for loading in
  the app).

These output folders are not in git; the scripts make them again. The
dataset as it is handed on (sketch maps, highlighted copies and its own
README for readers) is in `sketch_data_iteration_5/`.

## The errors

QA errors (each changes one kind of relation and nothing GMDA reads):

| Code | Measure | Error |
|---|---|---|
| Q1 | LeftRight | a route piece goes round a landmark on the other side |
| Q2 | Connectedness (+ OPRA) | a street stops short of its junction |
| Q3 | RCC | a park outline is opened round the building inside it |
| Q4 | DE9IM | a street no longer touches a building, or bends to touch one |
| Q5 | OPRA | a dead-end street is turned about its junction |
| Q6 | LinearOrdering | a route piece bulges so a landmark moves along the route |

GMDA errors (each moves where things are, and no QA relation):

| Code | Error |
|---|---|
| G1 | whole map rotated and scaled |
| G2 | whole map stretched sideways |
| G3 | whole map sheared |
| G4 | a landmark moved |
| G5 | a junction slid along its street |
| G6 | a landmark rotated, scaled or sheared |

Mistakes people make when drawing from memory (used alone in T1 and in the
heavy maps; their answer key is measured on the map):

| Code | Error |
|---|---|
| SN | two nearby, parallel streets labelled with each other's names |
| SR | the same, with a street on the route: the route stays where it was drawn, only the names swap |
| ML | a building drawn on the other side of the route, or two buildings in each other's places |

No-error maps: N0 is the control (the base map drawn as a sketch), N1 to
N3 scale and move the whole map, N4 is an exact copy of the base map.

## The tiers

- **T1, one error:** each error type alone. Most types have a second map
  with the error in another place (`-r2`), so each result rests on more
  than one example.
- **T2, two errors:** two of the same type, pairs of types (QA + QA,
  GMDA + GMDA, QA + GMDA), and a name swap or misplaced building (SN, SR,
  ML) with a local GMDA error (G4, G5, G6).
- **T3, counts:** 2, 4, 8 and 16 errors, of one QA type or all QA types
  mixed, with no, light or strong whole-map distortion; three versions of
  each mix (r1 to r3). A base map often has too few places for 8 or 16
  errors of one type; those maps are skipped and listed in `skipped.csv`.
- **T4, heavy:** as many errors as fit on the map, of all types, at 25, 50,
  75 and 100 % of that number (h25 to h100). Each map has the errors of the
  one before plus more. Four versions (r1 to r4) with different errors; r2
  and r4 also have a light whole-map distortion.

Every map follows the same drawing rules: streets keep a clear gap to other
streets, buildings and their own ends, so that the validation service
leaves every map as drawn.

## The scripts

They work as a chain, from the base maps to the checked and highlighted
sketch maps.

### 1. Base maps

| Script | What it does |
|---|---|
| `base_preview.py` | Defines the three base maps S, M and L: streets, buildings, parks, water, the route. It can also draw preview pictures of them. |
| `sketch_templates.py` | Turns each base map into a template the generator works with: streets joined at junctions, the route in walking order, generic names (no real places). It also holds the hand-made changes: street parts with their own name (Station Rd, Lime Ave on S) and streets split into parts (Elm St on S, Main Rd on M). |
| `schematic.py` | Makes a slightly simplified copy of each base map, as a person would draw it (fewer bends, straighter lines), with every relation kept the same. This is the error-free starting point for all sketch maps. |
| `check_templates.py` | Checks the templates and draws them, so problems show up before generating. |

### 2. Drawing

| Script | What it does |
|---|---|
| `sketch_draw.py` | The hand-drawn style: wobbly ink lines, handwriting fonts (from `fonts/`), labels along streets. |
| `make_sketch_set.py` | Shared tools: draws a map as a sketch, writes the GeoJSON files and `alignment.json`, and applies whole-map distortions (rotate, stretch, shrink). It started as the generator of the first test set; the generator now uses it as a toolbox. |

### 3. Generating the sets (the main script)

| Script | What it does |
|---|---|
| `sketch_set2.py` | The generator. For each base map it finds every place where each error type can go, keeps only the errors that follow the drawing rules and change what they should, plans the maps by tier (T1 to T4), combines and draws them, and writes the answer key (and `skipped.csv`). It estimates QA with the accuracy service's own code, so it knows the score before the real check. |

### 4. Checking and highlighting

| Script | What it does |
|---|---|
| `check_sketch_set.py` | Runs every sketch map through the real SketchMapia pipeline (generalization, QA, GMDA), compares with the answer key and writes `results.csv`. |
| `check_validation.py` | Runs the validation service on every map and checks that it leaves the map as drawn (no ends snapped, no pieces merged). |
| `annotate_sketch_set.py` | Makes the highlighted copies: yellow for what changed, dashed red for where it was before. One version has a text listing the errors and relations; the app version has only the highlights. |

### Helpers and the older set

| Script | What it does |
|---|---|
| `paths.py` | Where the SketchMapia-Microservices folder is. |
| `check_discriminator_sketchmaps.py` | The code that runs the pipeline; `check_sketch_set.py` and `check_validation.py` use it. It started as the check for the first, small test set. |
| `make_discriminator_sketchmaps.py` | Makes that first, small test set (the "discriminator" set, before S/M/L). The drawing code also borrows from it. |

### The order to run them in

```
sketch_set2.py  ->  check_sketch_set.py  ->  check_validation.py  ->  annotate_sketch_set.py
   (make)            (check answers)          (check validation)        (highlight)
```

The others are used by these. `base_preview.py` and `check_templates.py`
are run on their own only when a base map changes.
