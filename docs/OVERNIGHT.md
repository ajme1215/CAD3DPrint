# Hand test (start here)

One round through everything new, about 20 clicks per part. I did part A and B myself in the real window on a virtual screen, with
the mouse and keys. Close a program window that is still open first: it runs the older version.

```
cd ~/Projects/CAD3DPrint/.claude/worktrees/overnight
../../../.venv/bin/python -m ui_desktop.app
```

**A. A plate**
1. **Sketch XY**, **Rectangle**. Click the origin, move the mouse up and to the right, type `60`, Tab, `40`, Enter. **Finish Sketch**.
2. **Extrude**, type `10`, OK. Zoom in with the wheel.
3. **Hole**: click the top face, then click near the left front corner. OK.
4. Solid > **Linear Pattern**: "Hole 1" is ticked. Count `3`, Spacing `15`, OK. *You see 3 holes in a row, and before OK a yellow line for the direction.*
5. Solid > **Measure**: click the rim of the first hole, then of the second. *"Between centres: 15.000 mm" and a yellow line between them.* OK.
6. Solid > **Mirror**: click the right side face. *The plate is twice as long.* OK, then Ctrl+Z.
7. **Fillet**: click the top face, Radius `2`, OK.
8. Solid > **Shell**: click the top face, thickness `1.5`. *A tray with a rounded edge and a tube round every hole.* Type `30`: *a red message
   says to type a thinner wall, and OK is off.* Type `1.5` again, OK.
9. Double-click "Linear Pattern 1" in Feature History, Count `2`, OK. *One hole and its tube are gone; a warning says that the fillet misses one
   edge, which is right.* Ctrl+Z.
10. File > Save Project, close the program, start it again, File > Open Project. *Everything is still there.*

**B. A disc** (File > New Empty Part)
1. **Sketch XY**, **Circle**. Click the origin, type `40`, Enter. **Finish Sketch**. **Extrude** `5`, OK.
2. **Hole**: click the top face, then click near the rim. OK.
3. Solid > **Circular Pattern**: Count `6`, OK. *Six holes evenly round.*
4. Solid > **Offset Plane**: click the top face, Offset `15`, OK. *An outline floats above the disc.*
5. Sketch > **New Sketch on Offset Plane**. **Circle** at the middle, `10`, Enter. **Finish Sketch**. **Extrude** `5`, OK.
6. Double-click "Plane 1", Offset `5`, OK. *The small cylinder moves down with it.* Ctrl+Z.

**C. Your sketches** (Drawing Studio (AI) > Add Photo(s) > Analyze Drawing; number = end of the photo name)
1. **64**: the two kinds of leg board and the front view. The leg's length and the front view's overall width say "Review".
2. **63**: the small frame, every size "Review". Type the real width and height.
3. **68**: only a note that it is drawn in 3D.
4. **65, 66, 67**: the same as before.

**D. A bracket without its thickness** (draw an L on paper: outside sizes, width of the legs, hole size, but no thickness)
1. Drawing Studio (AI) > Add Photo(s) > Analyze Drawing. *The L is drawn, and the cursor is already in the Part Thickness box.*
2. Click **V1** to get the part as drawn (V4 is preselected: it rounds corners and makes screw holes bigger).
3. Click **Send to 3D CAD** without typing. *Nothing is built; the cursor is in the Part Thickness box.* Type `4`, Enter.
4. **Send to 3D CAD**. *The L with its holes; the size at the bottom ends with 4.00 mm.*
5. File > Export STL. Open the file in the slicer. *Same size, no repair needed.*

**E. Sketches it does not understand** (Drawing Studio (AI) > Add Photo(s) > Analyze Drawing)

*Out of date since the solid parts were built: only the Allen wrench and the box with a thread still cannot be built. The others open the form "What Is This Part?" (`docs/SOLIDS_PLAN.md`).*

1. The seven new sketches (bent bracket, pyramid, Allen wrench, box with thread, two bushings, hex pin), one at a time. *"This sketch was not
   understood", the reason, and both send buttons are grey. No part.*
2. A flat plate with every size written. *It is built as before.*
3. A flat plate without its width. *It asks for the overall width and builds nothing until it is typed.*

---

# Overnight run, 2026-12-22

Each goal is on its own branch, built on the one before. Nothing is pushed and `main` is untouched.

| Goal | Branch | State |
|---|---|---|
| 1. Merge of holes and edges | `holes-and-edges` | committed |
| 2. Fix the 3 failing text-reading tests | `text-reading-fixes` | done, all tests pass |
| 3. Stage 2 CAD tools | `cad-stage-2` | done, all tests pass |
| Next day: tools tried in the window, Shell with fillets | `tools-hand-test-fixes` | done, all tests pass |
| Bracket sketch to STL | `bracket-to-stl` | done, all tests pass |
| 4. Small frame, leg and front view sketches | `sketch-reading-frame-leg-front` | leg and front view read; small frame has no sizes to read; the 3D sheet is only listed |

## How to test
See "Hand test" at the top. The overnight folder has the newest branch open. To try an older branch, run `git switch <branch>` in that folder first (your project folder is not touched by that).

## Goal 1: the merge
- **The merge was not committed when I started** (git was still in the middle of it). While I was running the tests, your
  other Claude session "Holes-and-edges branch merge" committed it as `b9a174d`. I checked that commit: it is a proper merge of both
  branches.
- **My commit `5cb8ebc` has a wrong title.** It says "Merge remote-tracking branch ..." but it only adds this file. I left it,
  because the rules say never to rewrite history.
- **I work in a separate folder**, `.claude/worktrees/overnight`, because two other Claude sessions were open in the
  project folder. The project folder itself stays on `holes-and-edges`. How to try a branch: see "How to test" below.
- **Tests:** 8502 tests, 8499 passed, 3 failed. The 3 are the known text-reading tests that goal 2 is about:
  `5992` and `5991` in `test_label_reading`, and `test_harness_settings_routing_and_non_ai_fallback`.
- You have not hand-tested this part yet: use the "Phase 3B run 2" checklist in `docs/HISTORY.md` §4.

## Goal 2: the 3 failing text-reading tests
**Done: 8506 tests, all pass** (8502 from before plus 4 new ones). No test was changed, weakened or skipped.

What was wrong, and the fix (`sketch_ingest/label_ocr.py`):
- **"80 mm" was not read** on one photo because the wavy "mm" spoiled the read of the digits beside it. The number and the unit
  are now also read apart and joined again. That only counts when the rest reads as a clean unit and every digit has its own
  drawn character, so digits are never made up.
- **"50" was read as "56"** on another photo. A drawn loop that fills the whole character is now taken as a 0: the loop of a 6
  or 9 leaves room for its tail. A digit with two loops, one above the other, is an 8 also when it was read as a 3.
- **Found on the way:** Tesseract got very slow when the computer was busy (11 seconds instead of 0.1), because its own threads
  waited for each other. Each launch now uses one thread. The reads are the same.

Only tested on this computer (Linux, Tesseract 5.5.6), not on Windows.

Not done: text written upright along an edge (turned by 90 degrees) is read as before, without the split.

## Goal 3: stage 2 CAD tools
All tools are in the **Solid** menu, below Chamfer. Every tool works the same way: click on the model, look at the preview, OK
(or Enter). It is then a line in Feature History: double-click it to edit it. Ctrl+Z takes it back.

Tests: `tests/test_tools_core.py` (exact numbers) and `tests/test_tools_ui.py` (menu, clicks, undo, edit, save and reload).

### Measure
Choices:
- A measurement is a line in Feature History, so it is saved, can be edited, and is measured again when the part changes. It
  never changes the part.
- It measures the part as it is at that place in the history. If a measured face is gone, the line shows an error. It never
  measures another face instead.
- Two holes give the distance between centres, a hole and an edge give the distance from the hole's centre.

Click test:
1. File > Load Sample: Mounting Bracket.
2. Zoom in. Solid > Measure..., then click the rim of a hole: the panel shows its diameter.
3. Click the rim of a second hole: "Between centres" and "Closest distance", and a line between them in the view.
4. OK. Feature History has "[Measure] Measure 1" with the two values under it.
5. Double-click it, press Clear, click one straight edge, OK: it now shows the edge's length.
6. Ctrl+Z: the two hole values are back. Save, open the file again: the measurement is still there.

### Mirror
Choices:
- It copies the whole part, or only the features you tick (extrudes, revolves, holes, and mirrors of those). Fillets and
  chamfers cannot be copied on their own: use Whole body for those.
- The mirror plane is XY, XZ, YZ or a flat face you click. The copy follows that face when the part changes. If the list says only
  "Clicked face", the face was made by several features (like the bracket's sides) and the plane stays where it was.
- A feature selected in Feature History when you start is ticked for you; otherwise Whole body is.
- It warns when a copied hole misses the part, or when the part falls into separate pieces.

Click test:
1. File > Load Sample: Mounting Bracket.
2. Solid > Mirror..., then click a flat side face of the bracket: the preview shows it doubled, with the mirror plane as a
   rectangle. OK.
3. Double-click "[Mirror] Mirror 1" in Feature History. Under Copy, tick only "Counterbore Cut" and choose the YZ plane: a warning
   says that the copy misses the body. OK.
4. Ctrl+Z: the doubled bracket is back. Ctrl+Z again: the plain bracket.

### Linear Pattern
Choices:
- One direction per pattern: X, Y, Z or a straight edge you click. For a grid, make a pattern of the pattern.
- Count includes the original. Spacing is from one to the next.
- It copies the feature selected in Feature History, otherwise the last one that can be copied.
- It says how many copies miss the part.

Click test:
1. Make a plate: sketch a rectangle on XY, Extrude 10 mm. Solid > Hole..., click the top face, click near one corner, OK.
2. Solid > Linear Pattern...: "Hole 1" is ticked. Set Count 4 and Spacing 10, look at the preview, OK.
3. Solid > Linear Pattern... again: "Linear Pattern 1" is ticked. Choose Y axis, Count 2, OK: a grid of 8 holes. If the copies go
   off the plate, tick "The other way".
4. Double-click "[Pattern] Linear Pattern 1", change Count to 3, OK: the grid has 6 holes.
5. Ctrl+Z: 8 holes again.

### Circular Pattern
Choices:
- The axis is X, Y or Z through the origin, or an edge you click: a round edge gives the axis through its centre, a straight
  edge is the axis itself.
- 360 degrees spaces the copies evenly all round. A smaller angle goes from the first copy to the last.
- A Through All cut is made longer for its copies, so that it still goes through when it is turned.

Click test:
1. Make a disc: sketch a circle of radius 20 at the origin on XY, Extrude 10 mm. Solid > Hole..., click the top face, click near
   the rim, OK.
2. Solid > Circular Pattern...: "Hole 1" is ticked and the axis is Z. Set Count 6, OK: six holes evenly round.
3. Double-click "[Pattern] Circular Pattern 1", set Angle 90 and Count 3, OK: three holes within a quarter turn.
4. Double-click it again and click the rim of the disc: the Axis list shows that edge. Cancel.
5. Ctrl+Z: six holes again.

### Shell
Choices:
- Walls are measured to the inside, so the outside size stays the same.
- At least one face must be open. A fully closed hollow cannot be printed well, so it is not offered.
- Holes keep a wall round them, like in other CAD programs.
- The result is checked: every wall is as thick as asked, and no lump is left inside. If the CAD kernel cannot do it, you get an
  error and the part stays as it was.
- Next to a rounded edge the opening keeps a whole wall, so it is a bit smaller than the inside, with a small lip all round.

Known limit: free-form parts (the sample pulley) and the back of the sample bracket often still fail. The message then says what
to do. On the sample bracket the first preview can take about 6 seconds; after that it is remembered.

Click test:
1. Sketch a rectangle on XY, Extrude 20 mm.
2. Solid > Shell..., click the top face, type 2 for the wall thickness: the preview shows a box. OK.
3. Double-click "[Shell] Shell 1", also click a side face, OK: that side is open too.
4. Double-click it again and type 50: an error in red, and OK does nothing. Cancel.
5. Ctrl+Z: only the top is open again.

### Offset Plane
Choices:
- It starts from an origin plane, a flat face you click, or another offset plane. A negative offset goes the other way.
- It works in an empty part too.
- A sketch on it stays on it: change the offset and the sketch, and what was made from it, go along. The same for a mirror about
  it. If you delete the plane, they stay where they were, with a warning.
- It is drawn as an outline. Right-click it in Feature History to hide it.

Click test:
1. Sketch a rectangle on XY, Extrude 10 mm. Solid > Offset Plane..., click the top face, type 15, OK: an outline floats above.
2. Right-click "[Plane] Plane 1" > New Sketch on This Plane (or Sketch > New Sketch on Offset Plane). Draw a circle, finish the
   sketch, Extrude 5 mm.
3. Double-click "[Plane] Plane 1", type 5, OK: the cylinder moves down with it.
4. Ctrl+Z: it is back up.
5. Right-click the plane > Hide Plane: the outline is gone.

### Checked for all tools
- All six were run in the real window with its 3D view on a virtual screen (Xvfb).
- Not checked: Windows, and your own hands on the mouse.

## Goal 4: small frame, leg and front view
I never opened the photos. I only looked at the text and numbers that the program and the local 8B model gave.

What is on the three sheets that did not work (number = end of the photo name), and what comes out now:

| Sheet | Before | Now |
|---|---|---|
| 63, small frame | "35 x 100 x 2 mm", marked as written | shape with its openings, **every size marked "not written"** |
| 64, leg and front view | one rectangle with wrong sizes | leg: three boards, width of each read. Front view: 5 sizes read and put in the right place |
| 68, the table drawn in 3D | an L-shape that is not there, two sizes marked as written | no shape: a note that it is drawn in 3D, and the sizes that were read. Nothing is used |
| 65, 66, 67 (worked before) | right | **the same as before**, compared line by line after a live read |

**Please check this first:** the model finds no size at all on the small frame. The "35 x 100 x 2 mm" from before came from the
example in the program's own question. If you did write sizes on that sheet, they are too faint to read.

How it works (`sketch_ingest/panel_reader.py`):
- The lines and openings come from the ink, not from the model.
- The model is asked twice, with two picture sizes. A size only counts when both answers agree on it, there is handwriting at
  that place, and it fits the scale of the drawing. Anything else is listed as "Perhaps" or "Also read".
- What is not written gets a value from the drawing, marked "Review", and is listed under "MISSING DIM".

Choices:
- A leg of boards side by side becomes a cut list: one part per board width, with "make 2" for equal boards.
- A front view becomes one flat part with openings. An opening without a line at the bottom stays open.
- 3D drawings are not turned into a shape. That would be guessing.
- Now for all sheets: when no overall size is written, the size is shown and marked "Review". Before, it was 100 mm without a word.

Known limits:
- Sizes of single openings cannot be typed in the Studio, only the overall width and height (the openings go along). If that
  changes a size that was written, it is marked "Check Value".
- The small frame has no line at the left and at the bottom. The left edge is taken where the lines end; the bottom stays open.
- The leg's length and the front view's overall width are not written, so they are estimates.
- The program can turn a sheet with many upright lines by 90 degrees by itself, because it takes them for ruled paper. That happened with my
  made-up table, not with your sheets. I did not change it.

**Tests: 8572 tests, all pass.** New ones: `tests/test_panel_reader.py`, with made-up sheets. Also tried without saving it as a test: 60 variations of tilt, size, wobble and
pencil strength of the made-up frame and table (all found), and three made-up sheets without any size, read live (nothing invented).

Click test:
1. Open the Drawing Studio (AI), choose photo ...64. Expect three parts: the two kinds of board of the leg and the front view. The leg's
   length is marked "Review".
2. In the front view, type the real overall width: the "MISSING DIM" line for it goes away.
3. Choose photo ...63: a frame with openings, all sizes "Review". Type the real width and height.
4. Choose photo ...68: a note says that it is drawn in 3D.
5. Choose ...65, ...66 and ...67: the same as before.

## Next day: the tools in the real window, and Shell with fillets
Branch `tools-hand-test-fixes`. **Tests: 8594 tests, all pass.** Measure, Mirror and Linear Pattern were run with real mouse clicks.

What was wrong in the 3D view, and is fixed:
- **Faces could hardly be clicked.** An edge within 13 pixels won over the face under the mouse: 477 of 507 points on the bracket gave an
  edge. Now it is 6 pixels.
- **Edges and faces behind the part were picked.** Now only what you can see is picked (in Wireframe also what is behind). This is also
  better for Hole, Fillet, Chamfer and Sketch on Face.
- **The line of a measurement and of a pattern's direction was hidden inside the part.** They are now drawn over it, in yellow.
- Copies that land on holes that are already there said "they miss the body". They now say that there is no material there.

Shell with fillets (`cad_core/modeling/shell_ops.py`): the CAD kernel cannot end a wall at an open face that runs smoothly into a
rounded edge. In that case the hollow is now made as a body of its own and cut away. All results still go through the same checks.
I tried 11 parts with 4 open faces and 6 wall thicknesses each. Boxes with rounded edges and holes: 214 of 216 work (before: 63),
and in the other 2 there is no room for an opening. The bracket: 19 of 24 (before: 1 of 24).

## Bracket sketch to STL (branch `bracket-to-stl`)

Checked with made-up sheets (a flat L with 3 holes, a plate with 4 holes, an angle bracket from the side), thickness left out, in the real
window with the real local model: read, type the size, send, export. All sizes came out exact and the STL files are closed.

Found and fixed:
- Clicking into the thickness box and typing put the digits into the sentence "Not on the drawing: 10 mm will be used". They were ignored and
  the part came out 10 mm thick. Enter in the box opened the Local AI Settings.
- Sending without a thickness built 10 mm without a question. Now it asks.
- The width of a leg was taken as the thickness, so nothing seemed to be missing.
- An angle bracket (thin L) became a solid block, without AI every L did. A pointer line across the edge left a notch.
- On a crooked photo the holes of an L were up to 3.5 mm off. Without AI a misread number could become the thickness.

Limits: the 3D part is built from one view. Holes in the upright leg of an angle bracket have to be added in 3D with Hole. The sheets were
drawn by a program with a pencil-like line, not photographed: a real photo of a real hand drawing is still to be tried (test D).
