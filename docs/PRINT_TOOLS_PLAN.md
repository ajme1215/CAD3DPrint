# Print tools: print checks, text, threads (roadmap stage 4)

**State: plan. Only part 1 (print checks) is built now; then the owner tests before text and threads.**

## 1. Print checks (built first)
**What the owner gets:** Tools > **Check for Printing** opens a panel. Every problem is one row in plain words, and is coloured on the part. Click a row: that
place lights up. The part itself is never changed.

| Check | A problem when | How it is found |
|---|---|---|
| Too big for the printer | the part does not fit the build space as it stands | turned on the plate in steps of 1 degree; the message says if turning it, or laying it on another side, helps |
| Steep overhang | a face looking down leans out more than 45 degrees and does not lie on the plate | triangles of the mesh, joined into one area per place |
| Thin wall | less than 0.8 mm of material between two opposite faces | short lines from many points of the surface straight into the part |
| Hole too small | a round hole narrower than 2 mm | round inside faces of the exact part, not the mesh |

**Rules**
1. "Up" is Z, as the part is drawn, and it stands on its lowest point. The panel says so.
2. The limits are in the panel, in the units of the part, and are remembered on this computer, not in the project. Start values: 220 x 220 x 250 mm, 0.8 mm,
   45 degrees, 2 mm.
3. A false alarm is as bad as a missed problem: sharp edges are not thin walls, 45 degrees exactly is fine, a round inside corner is not a hole.
4. After a change of the part the old marks go away and the panel asks to check again. Nothing old is ever shown as true.
5. A check that cannot be done says so. It never says "no problems" then.
6. Export is not blocked.

**Code:** `print_export/print_checks.py` (no window code; numbers in, problems with their triangles out), `ui_desktop/print_check_panel.py` (table and limits),
coloured triangles in `viewport.py`.
**Steps, one commit each, with tests:** too big and overhangs; thin walls; small holes; panel and colours; fresh review.
**Not now:** turning the part for the owner, bridges measured exactly, narrow slots and gaps, supports, strength.

## 2. Raised and cut text (after the owner's test)
- A feature like the others: click a flat face, type the text, height of the letters, raised or cut, depth, position, angle. Preview, OK, undo, save.
- The outlines come from a font file with the kernel's own text builder (tried: "M3 Test 80 Ø" builds in 0.04 s and is valid).
- **The font travels with the program** (one bold font with a free licence), so a file gives the same part on Windows and Linux. System fonts later.
- The text follows its face like a sketch does. Letters that hang over the edge are said, not cut off silently.
- Checked with volumes: raised text adds and cut text removes the area of the letters times the depth. The print checks then say when strokes are too thin.
- Steps: outlines and font; feature with rebuild, save, load; panel and preview; review.

## 3. Printable threads (last, the most risk)
- On a round face: outside thread on a rod, inside thread in a hole. M4 to M30 coarse from a table, with a gap for printing (0.2 mm to start with).
- **Tried: a cut M20 thread is right, but for M8 the kernel removed the whole rod and still called the result valid.** So every thread is checked against the
  volume worked out by formula, and is refused when it does not fit. Try first: a thread built as its own body, joined to a thinner core.
- Below M4 the panel offers the heat-set insert or tap hole that the hole wizard already has.
- Steps: thread body with volume checks for the whole table; feature with rebuild, save, load; panel; a printed bolt and nut by the owner before more sizes.
