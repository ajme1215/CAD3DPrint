# Print tools: print checks, text, threads (roadmap stage 4)

**State (2026-12-24): parts 1 (print checks) and 2 (text) are built and reviewed on the branch `print-tools`. Part 3 (threads) is next.**

## 1. Print checks (built first)
**What the owner gets:** Tools > **Check for Printing** opens a panel. Every problem is one row in plain words, and is marked in red on the part. Click a
row: that place lights up, also through the part. The part itself is never changed.

| Check | A row when | How it is found |
|---|---|---|
| Too big for the printer | the part does not fit the build space as it stands | turned on the plate in steps of 1 degree, then laid on its other sides. If turning is enough, that is a note and not a problem |
| Steep overhang | a face looks down, leans out more than 45 degrees, and reaches too far from what holds it up: a ledge of more than 2 mm, a ceiling of more than 10 mm between its walls, or a start in the air, also of a point or a level edge | triangles of the mesh, joined into one area per place. A free edge held at both ends is a bridge, any other one the rim of a ledge |
| Thin wall | less than 0.8 mm of material between two nearly parallel faces | a point about every millimeter of the surface, and a short line from there into the part. Shown as dots, because a flat face is only two big triangles |
| Hole too small | a round, straight hole narrower than 1.5 mm | round inside faces of the exact part |

**Rules**
1. "Up" is Z, as the part is drawn, and it stands on its lowest point. The panel says so.
2. The limits are in the panel, in the units of the part, and are remembered on this computer, not in the project. Start values: 220 x 220 x 250 mm, 0.8 mm,
   45 degrees, 1.5 mm. The printer is not known, so these are common ones. The 2 mm and 10 mm of the overhangs are fixed.
3. A false alarm is as bad as a missed problem. A little slack: 1 degree for overhangs, 0.05 mm for walls. A wedge of 30 degrees is not a thin wall; one of
   15 degrees or sharper is listed, because its edge really is too thin.
4. The result is forgotten when the part changes, and when a sketch, a feature or a tool is opened. The panel then asks to check again. A units switch keeps it
   and writes the texts anew.
5. A check that cannot be done says so. The panel never says "ready to print", only "Nothing found by these 4 checks".
6. Steps that failed and bodies that are not shown are named: they were not checked.
7. Export is not blocked.

**Code:** `print_export/print_checks.py` (no window code; numbers in, problems with their places out), `ui_desktop/print_check_panel.py` (table and limits),
marks in `viewport.py`.
**Steps, one commit each, with tests:** too big and overhangs; thin walls; small holes; panel and marks; fresh review.
**Not checked:** tapered holes and holes drawn with lines, slots and gaps, how well the part sticks to the plate, strength. **Not built:** turning the part for the
owner, supports.

### What the challenge changed (fresh subagent, 2026-12-24)
- One row per steep area gave 173 rows on the sample bracket, and one for every sideways screw hole and small fillet. With the reach rule the bracket has 2.
- Colouring whole triangles for thin walls marked 40,400 mm2 where 800 mm2 were thin. So: dots.
- The limit for holes was 2 mm, which marked the program's own M2 tap hole of 1.6 mm. So: 1.5 mm.
- Round walls exactly on the limit measure up to 0.025 mm thin on the mesh. So: 0.05 mm slack.
- Known misses: a flat ledge of 2 mm may droop; walls of 0.75 to 0.8 mm are not listed.

### What the review of the finished checks changed (fresh subagent, 2026-12-24)
- Round pegs out of a wall were missed or called a ceiling; pointed ledges were too short; small pockets in a side face were false alarms.
- A bar standing on its edge and a pointed hook tip in the air were missed, because none of their faces is steep.
- The turn note now says which way. A failure message is forgotten too when the part changes.
- The wall limit goes up to 5 mm: 20 mm (0.8 typed on a part in inches) took 5 GB of memory.
- Left as it is: a long thin rod that only fits leaning is called too big; each arm of a star gets its own row; while the body is hidden the rows are listed, but
  nothing lights up; a round bottom edge of about 4 mm is listed (it sticks out 2.3 mm).

## 2. Raised and cut text (built and reviewed, 2026-12-24)
**What the owner gets:** Solid > **Text...**: click a flat face, type the text. Raised or cut, letter height (of a capital letter), depth, position, turn. The first
click puts the text in the middle of the face, further clicks move it, **Middle of the Face** brings it back. Double-click it in the history to change it.

**Rules**
1. The font (Open Sans Bold, SIL Open Font License) is in `cad_core/fonts`, so a file gives the same part on every computer. No system fonts.
2. `font_outlines.py` reads the font file itself. The kernel's text builder only takes a path, which is not safe on Windows with letters like "ü" in a folder name; it is
   used in the tests as the independent check.
3. The text follows its face like a sketch does. If the face is gone, the step fails and says so; letters are never put in the air or inside the part.
4. The change of volume is compared with the letters. A text that changes nothing, removes the whole part, or touches an edge in one line is refused.
5. Said as a warning: letters that do not lie fully on the face, letters that go through, loose pieces such as the middle of an "O".
6. Two letters always keep at least 3 % of the letter height between them ("AA" and "VV" touch in this font, and no slicer takes that).
7. Finished texts are remembered (16), because every change rebuilds all steps. A new text of 50 letters takes about 1.5 s.
8. Shell after a text is refused at once: the kernel tried for half a minute and failed every time.

**Not built:** several lines, other fonts, text on round faces, writing from right to left, closer spacing of pairs such as "AV".

**What the review changed** (fresh subagent, 2026-12-24): rules 4 (nothing changed, whole part), 6, 7 and 8, invisible characters in pasted text, and an older mistake: flat faces of
chamfers, turned parts and mirrored copies looked into the part instead of out of it. Sketches and holes clicked on such faces were turned the wrong way too
(`planes.outward_normal`). Files keep the planes they were saved with.

## 3. Printable threads (last, the most risk)
- On a round face: outside thread on a rod, inside thread in a hole. M4 to M30 coarse from a table, with a gap for printing (0.2 mm on each side to start with).
- **Tried: a cut M20 thread is right, but for M8 the kernel removed the whole rod and still called the result valid.** So every thread is checked against the
  volume worked out by formula, and is refused when it does not fit. Try first: a thread built as its own body, joined to a thinner core.
- Below M4 the panel offers the heat-set insert or tap hole that the hole wizard already has.
- Steps: thread body with volume checks for the whole table; feature with rebuild, save, load; panel; a printed bolt and nut by the owner before more sizes.
