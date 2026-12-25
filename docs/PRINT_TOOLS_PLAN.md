# Print tools: print checks, text, threads (roadmap stage 4)

**State (2026-12-24): all three parts (print checks, text, threads) are built and reviewed on the branch `print-tools`. The owner's click tests are open.**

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

## 3. Printable threads (built and reviewed, 2026-12-24)
**What the owner gets:** Solid > **Thread...**: click the side of a rod or the wall of a hole. The size is suggested (M4 to M30, coarse), the gap is 0.2 mm. Along the
whole face, or a length from the open end or the other end. Double-click it in the history to change it.

**Rules**
1. Nothing is cut along a screw line: for M8 the kernel once removed the whole rod and called it valid. The threaded stretch is computed as a body of its own that
   runs out into a plain circle at both ends (`thread_ops.thread_body`), and joined at flat faces and circles. Its volume is compared with the formula.
2. **Gap:** the shortest distance between a printed screw and a printed nut, on every side of the thread. Each part gives half. "The other part is metal": this part
   gives all of it. A gap that leaves nothing to hold is refused, a weak one is a warning (M4 at 0.2 mm).
3. The hole may be drawn as a tap hole or at the full width; the nut is the same. A 5 mm hole is taken as M6, because that is the tap hole of Solid > Hole.
4. What is inside a rod or hole stays: a bore, a socket, a letter in the tip, a pin. Too close to the thread is refused, with the width that fits.
5. Chamfers, points and countersinks at an open end are trimmed only as far as the other part needs. If a nut or screw cannot get to the thread, that is said.
6. The thread follows the sketch point its rod or hole is drawn around. On an axis with several holes it stays in the same one of the row; when their number changes,
   the nearest is taken and a warning asks to check.
7. A mirrored thread is left-handed; that is said. Chamfer, Fillet and Shell after a thread are refused at once, with what to do instead.
8. Below M4 the message points to the tap hole and the heat-set insert of Solid > Hole.

**Speed:** M8 x 30 about 0.5 s, M8 x 140 about 3 s for the first preview; later changes of the part 0.1 to 0.2 s (`operations.analyze_shape` remembers threaded parts).

**Not built:** fine threads, inches, left-handed threads, pipe threads, threads on rods or holes that something cuts into from the side.

**What the review changed** (fresh subagent, 2026-12-24; 17 findings, all worked in): rules 4 to 7 (before, a bore under a chamfered tip was filled without a word), the
metal tick, the M6 suggestion and the speed. It also found that thin round pins were no longer reported by the print checks (a mistake made the same day) and
false alarms on threads. Now a sliver of the mesh is compared with the real face behind it. An older mistake was fixed on the way: a slope that starts on a floor,
such as a funnel on a plate, was reported as starting in the air.

**Not tried:** Windows, and a printed bolt and nut. The gap of 0.2 mm is a common value, not a measured one.


## 4. Lay Flat (built and reviewed, 2026-12-24)
**What the owner gets:** Tools > **Lay Flat...** (also in the Printing tab): click a flat face, and the part stands on it for printing. The program shows it on the
printer bed at once. **Stand as Drawn** takes it back. When the check finds overhangs and another side is better, a button lays the part there and checks again.

**Rules**
1. It is no step of the history and never moves the design. It is saved with the project (`"lay_flat"`, only when used), and each change is one undo step.
2. The print checks, STL and 3MF use the part as it stands; STEP, sketches and all tools use it as it is drawn. Opening a tool or sketch goes back to the design.
3. The part turns the shortest way, keeps its place on the plate, and its lowest point is at Z = 0. Without Lay Flat, files are what they always were.
4. A face is refused when it is not flat, or when another place of the part reaches lower.
5. The face is found again after every change, by the plane that the step that made it has now, or else by the plane it had. A slot through it does not matter, nor which
   steps share it. When it is gone, or something reaches lower now: the status line, the line under the view and the Printing tab say so, the part stands as drawn, and
   STL / 3MF ask first. A face in another plane is never taken.
6. **Better side** (`print_export/better_side.py`): the 12 largest flat sides on which the part does not fall over are checked for overhangs and size. One is offered
   only when at most half as much area hangs over there, or when the part fits the printer only there.

### What the review of Lay Flat changed (fresh subagent, 2026-12-24)
- A side that several steps share was called gone when one of them changed. Now the plane counts.
- A new step can get the number of a deleted one, and its face was taken for the chosen one. Now a deleted step is forgotten; with no step left, the choice is too.
- The better side counted places: a side with one huge overhang won over two small ones. Now the area counts, and the part must not be tippy (10% of its height).
- The overhang check looked at each of thousands of tiny bits of a thread separately: a 100 mm M8 rod took about 21 s, now under 3 s, with the same answers.
- A changed limit no longer switches the view to the bed; a part that is gone is no longer said to stand on a face; a top that leans by 0.05 degrees can be stood on.

## 5. Move / Rotate (built 2026-12-24)
**What the owner gets:** Solid > **Move / Rotate...**: type how far the part moves along X, Y and Z and how far it turns, and see it before OK. It is a normal step of the
Feature History: double-click to edit it, tick it off, delete it, undo it.

**Rules**
1. The whole body turns about X, then Y, then Z, against the clock when the arrow of that axis points at you, and is then shifted. It turns around its middle (of the exact
   box around it) or around the origin.
2. The three distances are in the Sizes list and may have names and formulas; they may be 0 or negative. Angles are not in that list, as in every other step.
3. What is made on the part after the Move (sketch on a face, hole, fillet, shell, text, thread, mirror about a face, pattern along an edge) stays on the same place of the
   part when the Move is changed, ticked off or deleted. So does what is made on that (a pin on a boss on the moved part), and an offset plane from a face of it. Lay Flat
   keeps its face too.
4. What is drawn on an origin plane stays where it is, before and after the Move: the Move takes along the body, not the sketches it was drawn with.
5. Each pick on a moved part keeps where the part had been moved to then (`placement.Put`, `"put"` in the file, only after a Move). `BuildResult.places` says where each
   step and body is now, and `placement.carry` takes the pick along. Files without a Move are what they always were.
6. `moved_parts.py` keeps account of what goes along: a step made on something that was moved gets its place. A face no step is known to have made belongs to the step whose
   shape it lies on, else to what most of its border touches (`put_at`). A pick is only looked for where its own thing is now: never a second try at the old place.

**What the review of Move / Rotate changed (2026-12-24):** a fresh subagent found six things, all reproduced.
- Fixed: what was made on a boss that was made after the Move stayed behind; copies about a round edge could turn the other way round; when the step under something was ticked
  off or deleted, it stood where the part was before the Move changed; something on a chamfer of a part that was *not* moved jumped along, and Measure could take the next
  hole; a thread on a body that was moved and then joined; a damaged file now says so.
- Left: (a) when a kept body was joined to another one (`keep_tool`, only possible by hand in the file), a Move of one loses the links of the other; (b) each step of the live
  preview takes about a second on a part with a 100 mm M30 thread.


## 6. Printers by name (built 2026-12-24, branch `ui-polish`)
**What the owner gets:** at the top of the Printing panel a list **Printer:** with 52 models of Bambu Lab, Prusa, Creality, Elegoo and Anycubic, "Custom size" and the
owner's own printers. Choosing one fills in its size, and a part that was checked is checked again. **Size, Nozzle and Limits...** opens the rest.

**Rules**
1. The size of a printer from the list cannot be changed; **Add to My Printers...** makes a copy with a name, whose size can. "Custom size" keeps what was typed there.
2. Everything is remembered for each printer on this computer (`QSettings`, one entry per printer), never in the project. The program never looks anything up online; only a click
   on the name of the maker opens its page in the browser.
3. The program starts with the default printer, or without one with the printer used last. Limits typed before there was a list are the custom size now.
4. A nozzle fills in the thinnest wall (two lines: 2 x the nozzle) and the smallest hole (0.5 mm + 2.5 x the nozzle). With 0.4 mm that is 0.8 and 1.5 mm, as before. The
   rule for holes is a rule of thumb, not measured. Both can be changed; one that was typed stays when the nozzle changes. **Use Suggested Limits** takes both back.
5. A round bed: the smallest circle around the part, seen from above, must fit on it.
6. Too big: first every whole degree is tried, then closely between them, and the part is laid on up to 40 of its flat sides. What is said is the turn that misses by the
   least, rounded up to 0.1 mm, and also another side when the part misses by less there.
7. The mouse wheel scrolls the panel and never changes the printer or a box that is not in use.

**Where the sizes come from:** each printer in `print_export/printers.py` has the page or manual of its maker that was read on 2026-12-24 (`source`). What needed care:
- Prusa MINI+: the help page (FAQ) of Prusa says 180 x 210 x 220, its product page 180 x 180 x 180. The product page is right.
- Printers with two nozzles (Bambu Lab X2D, H2D, H2C): the room for one nozzle; the note in the panel gives the size for both.
- Bambu Lab P1P, P1S, X1 Carbon: the slicer keeps 18 x 28 mm in the front left corner free. The line under the printer says so; the check does not count it.
- Elegoo and Anycubic: their shops refuse automated reading, so their wikis and manuals were read.

**Left out, because no page or manual of the maker could be read that gives the size in mm:** Anycubic Kobra 2 Max (its page only says 88 litres). Not looked for: older or rarer
models, resin printers. "Custom size" takes any of them.

**Code:** `print_export/printers.py` (list, suggestions), `too_big` in `print_export/print_checks.py`, `ui_desktop/printer_store.py` (what is saved), `ui_desktop/printer_box.py`
(the panel). Tests: `tests/test_printers.py`, `tests/test_ui_printers.py`.
**Not tried:** Windows, and the sizes on real printers.

### What the review of the printer list changed (fresh subagent, 2026-12-24)
- A part drawn at a slant was called too big "also on another side", right above "On another side it fits the printer". Now it is also laid on its flat sides.
- The angle to turn was rounded, so it could say "about 0 degrees", or an angle at which the part was still over the edge by up to 0.3 mm. Now the angle it says is enough.
- Two open windows wiped out what the other one had changed on the same printer. Another nozzle wiped out a limit that was typed. A size still being typed was not used by the check.
- A damaged entry could stop the program from starting.
- **Left as it is:** below 260 px the panel would be cut off by 14 px; the program does not let it get narrower than 324. About 74,000 random parts were compared with a slow, thorough search: no
  wrong answer beyond 0.03 mm of the limit.
