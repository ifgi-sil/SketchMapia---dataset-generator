SKETCH MAP TEST SET - ITERATION 5
=================================

Folders
-------
  S/   small base map    170 sketch maps
  M/   medium base map   167 sketch maps
  L/   large base map    173 sketch maps

Each has three folders with the same file names, so a map can be looked up
in all three:

  sketch_maps/       The sketch maps as they are, with no highlights, each
                     with its .geojson file. 

  highlighted/       For reading. The sketch map with the changes
                     highlighted, and a short text underneath saying which
                     errors were put in and which relations changed.

  highlighted_app/   The same sketchmaps with only highlights but
                     no text, at the original size, together with the map's
                     .geojson file, so the drawing lines up with the
                     features in the app.


How to read a highlighted map
-----------------------------
  Yellow        a line or outline that was changed
  Dashed red    where that line or outline was before

Changes to the whole map (rotation, squashing, shearing) are not
highlighted; the text under the map names them.

The text under each map says:
  - the errors that were put in
  - which QA relations changed, by type (RCC8, DE-9IM, OPRA,
    Connectedness, Left/Right, Linear Ordering), and the overall QA recall
  - whether GMDA sees a change in the landmarks and in the junctions
  - a list of the individual relations that changed, by feature name
    


Error types
-----------
QA errors change relations between features but do not move any landmark
or junction, so GMDA should not see them:

  Q1  a route street takes a detour round a landmark  -> Left/Right
  Q2  a smaller inner street is drawn short and does  -> Connectedness
      not reach the street it should join                (and OPRA)
  Q3  a park outline is drawn round a building inside -> RCC8
  Q4  a building that touched a street no longer      -> DE-9IM
      does, or the other way round
  Q5  a dead-end street leaves its junction at a      -> OPRA
      different angle
  Q6  a route street bulges so a landmark appears     -> Linear Ordering
      at a different point along the route

GMDA errors move landmarks or junctions but keep every QA relation, so QA
should not see them:

  G1  the whole map rotated (10 or 40 degrees) and scaled
  G2  the whole map squashed in one direction
  G3  the whole map sheared (slanted)
  G4  one landmark moved within its block
  G5  one junction slid along its street
  G6  one landmark rotated, scaled or sheared

Mistakes people make when drawing from memory. These may change both QA
relations and GMDA, so what they change is measured on the map itself:

  SN  two nearby, parallel streets labelled with each other's names
  SR  the same, with one of the streets on the route: the route stays
      where it was drawn, only the names are swapped
  ML  a building drawn on the other side of the route, or two buildings
      drawn in each other's places

No-error maps:

  N0  an error-free copy (the control)
  N1  the whole map drawn smaller
  N2  the whole map shifted
  N3  the whole map drawn smaller and shifted
  N4  drawn with the exact base map shapes


Map names
---------
Names look like  S_T2_Q1+G4  =  base map _ level _ errors.

  T1   one error alone                       S_T1_Q3, S_T1_G1-L2, S_T1_SR
       a second map, same error elsewhere     S_T1_Q3-r2
  T2   two errors                            S_T2_Q2x2 (two of the same),
                                             S_T2_Q1+Q5, S_T2_Q3+G4,
                                             S_T2_SN+G4
  T3   several errors: 2, 4 or 8 (T3-2, T3-4, T3-8)
         Q2x4                one QA type, four times
         mix4-none-r1        four QA errors of mixed types, no GMDA change
         mix4-L1-r1          ... plus a light whole-map distortion
         mix4-L2-r1          ... plus a stronger whole-map distortion
  T4   heavy: as many errors as fit on the map, of all QA types plus
       SN, SR and ML, at 25, 50, 75 and 100% of that number (h25 ...
       h100); each map has the errors of the one before plus more.
       r2 and r4 also have a light whole-map distortion.

  -L1 / -L2      strength of a whole-map distortion (light / strong)
  -r1, -r2 ...   versions of the same recipe with different errors
                 (T3 mixes r1 to r3, T4 r1 to r4)

Some combinations do not fit on a map (too few places for that error, or
the result would break the drawing rules below); those are left out, which
is why S, M and L have different numbers of maps.


Groups
------
  separable   the errors are far enough apart not to affect each other,
              so what QA and GMDA find can be traced back to each error
  heavy       the T4 maps: many errors that may overlap
  interacting  a map with SN, SR or ML whose measured change differs from
               the intended one (for example, a building drawn in another
               place also changes a relation with a street next to it);
               its answer key is what the map really changes


Drawing rules every map follows
-------------------------------
  - A junction is where three or more streets meet; two streets meeting
    end to end are drawn as one street.
  - A building or park either touches a street or stays clearly away from
    it; nothing almost touches.
  - A street that stops short stops clearly short of the next street.
  - Every map passes SketchMapia's own validation unchanged (nothing gets
    snapped or merged when it is loaded).
