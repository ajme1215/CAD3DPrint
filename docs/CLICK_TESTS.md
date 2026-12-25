# Open click tests (start here)

Last updated 2026-12-24. Parts D, F and G were good. Open, in this order: **N (the AI helper)**, M (the printer list), L (the new layout), K (moving the view, clicking, tips), J (the new
look), H (Lay Flat), I (Move / Rotate), then the older A, B, C and E. The test copy has all of it, N too (moved on 2026-12-25). Part O needs a newer test copy. Start it with:

    cd ~/Projects/CAD3DPrint/.claude/worktrees/test && ../../../.venv/bin/python -m ui_desktop.app

Report what is wrong by its letter and step, for example "B3: ...". Older hand tests (parts A to E there) are still open in `docs/OVERNIGHT.md`.

## A. Bracket and rim, again (after the first click test)
1. Open the sketch `Bracket` (Ctrl+Shift+I). Both hole sizes should be empty, with the reason shown.
2. Fill in the rest and build it with one hole in the lying leg, near the end, measured from the corner.
3. Shorten that leg past the hole. The row of the hole should say Warning or Error, with the distance that fits. The hole does not move.
4. Build it again with the hole measured from the end, then shorten the leg. The hole should follow, without a warning.
5. Open the sketch `BushingWithRim`, correct the orange boxes, answer the questions and build it.

## B. Sizes panel
1. Build any part and click **Sizes** (group Inspect).
2. Double-click a value and type another size, also a fraction with a unit. The part should follow.
3. Type something impossible, such as a hole wider than the part. Nothing should change, and the reason shows in red below the table.
4. Shorten a bracket leg until its hole reaches the end. The change is made, with an orange warning.
5. Press Ctrl+Z a few times. Each press should take back one size.

## C. Names and formulas
1. Build a bracket with holes in both legs. In the **Sizes** panel select the Diameter of one hole, click **Name This Size...** and call it `bore`.
2. In the Formula box of the other hole type `bore * 2`. Change `bore` at the top of the table. Both holes should change.
3. In the Formula box of `bore` itself type `bore + 1`. It should be refused, with the reason.
4. Open the panel of the hole with `bore * 2` and type a plain number for its diameter. The Sizes tab should say "was bore * 2", and
   **Follow the Formula Again** should bring it back.
5. Press Ctrl+Z a few times, then save and open the project again. Names and formulas should still be there.

## D. Check for Printing (new, about 5 minutes)
1. File > Load Sample: Mounting Bracket, then **Tools > Check for Printing**. The Printing tab opens on the right with two rows about ceilings, one of
   18.1 mm and one of 12.6 mm. The top of the big stepped hole in the upright leg is red, in both widths.
2. Click a row. Its place turns yellow, also when you look from the other side.
3. Change a size in the **Sizes** tab. The rows and the red places go away, and the Printing tab asks you to check again.
4. New part: a box of 40 x 30 x 20. Shell it with 0.6 mm and the top open. Check: one row, "only about 0.6 mm thick", with red dots on the walls.
5. Click **Size, Nozzle and Limits...** and set Thinnest wall to 0.5. The row goes away and the panel says "Nothing found by these 4 checks". Click **Use Suggested Limits** (it was called "Use Common Limits"): it is back.
6. New part: a plate of 300 x 300. Check: "Too big". Click the row: a yellow frame shows the room in the printer.
7. Put a hole of 1 mm in any part. Check: "A round hole only 1 mm wide".
8. Switch the units to inches and back. The rows change their numbers and stay.
9. Choose your printer (part M). Close the program and open it again: it is still there.
10. Check a part you know well. Is something missing, or listed although it prints fine? That is the most useful thing to report.

## E. Changed by the review
1. Zoom in close on a part with fillets and click an edge. The right one should be picked.
2. Give the edge of a 10 mm thick plate a fillet of 5 mm on both sides (a full round). It should work.
3. Make a part with two bodies and export it. The program says which body is left out.

## F. Text (new, about 3 minutes)
1. File > Load Sample: Mounting Bracket, then **Solid > Text...**. Click the flat top of the lying leg and type `M3`. Raised letters show on the part.
2. Click another place on the same face: the text moves there. Click **Middle of the Face**: it goes back.
3. Choose **Cut into the part**, set "Turned by" to 90 and click OK. Press Ctrl+Z, then Ctrl+Y: the text goes and comes back.
4. Save, open the file again, double-click **Text 1** in the history and change the text. It should be there as you left it.
5. Export an STL and open it in your slicer. No repair message, and the letters are readable in the preview.

## G. Threads (new, about 5 minutes, and a print if you like)
1. Draw a 16 x 16 mm square and extrude it 6 mm. On its top, draw a circle 8 mm wide in the middle and extrude it 15 mm (add). Click **Solid > Thread...**, then the
   side of the rod: M8 is chosen and the thread shows. Click OK.
2. Press Ctrl+Z and Ctrl+Y, save, and open the file again. The thread should be there each time. Then change the rod to 20 mm long: the thread follows.
3. In a new project, extrude a 16 x 16 mm square 8 mm high and put a hole through it with **Solid > Hole**, size M8, tap drill. Then **Solid > Thread...** and click
   the wall of the hole. M8 should be chosen again. Click OK.
4. On both parts, run **Tools > Check for Printing**. With the threads standing up, no row should be about the thread.
5. Export both as STL and open them in your slicer: no repair message. If you print them and they are too tight or too loose, tell me; the gap is one number.

## H. Lay Flat (new, about 3 minutes)
1. New part: draw a 30 x 20 mm rectangle and extrude it 20 mm. On its top, sketch a 60 x 20 mm rectangle that sticks out to one side and extrude it 5 mm.
   **Tools > Check for Printing**: one row about a steep overhang, and under it "On another side nothing hangs over".
2. Click **Lay It on the Better Side**. The part turns over and stands on the blue printer bed, and the row is gone. Ctrl+Z takes it back, Ctrl+Y does it again.
3. **Tools > Lay Flat...**, then click another flat side: the part stands on that one. **Stand as Drawn** in the Printing tab takes it back.
4. Lay it on the top of the wide plate, export an STL and a STEP, save, and open the project again. In the slicer the STL stands on that side; the STEP file is as drawn.
5. In Feature History, suppress the wide plate. The program says that the face is gone, and does not take another one. Ctrl+Z brings it back.

## I. Move / Rotate (new, about 3 minutes)
1. Open a part with a hole or a boss. Solid > **Move / Rotate...**: type 20 for Move Z and 30 for Turn Y. The part must move while you type. Press Enter.
2. Sketch a circle on a slanted face of the moved part and extrude it 5 mm.
3. Double-click **Move 1** in Feature History and set Turn Y to 0 and Turn Z to 45, then Enter. The new boss must still sit on the same face.
4. Press Ctrl+Z twice and Ctrl+Y twice: the part must jump back and forth. Untick or suppress **Move 1**: the part is back where it was drawn, boss included.
5. Save, close, open again: everything is as you left it, and Move X / Y / Z are in the Sizes list.

## J. The new look (new, about 5 minutes)
1. Open any part. Drag to turn it: it never tilts sideways. Point at a corner of the part and roll the wheel: the zoom goes to that corner. Click the
   faces and corners of the cube at the top right: the view glides there.
2. Move the mouse over the part, then click a face and an edge. You always see what you would pick, and what is picked.
3. Make the window small, then as big as the screen. Open Hole, Move / Rotate, the Printing tab and a sketch in both. Is anything cut off?
4. Drag a panel wider and close the program. Open it again: the panel is as wide as you left it. **View > Reset Layout** takes it back.
5. Open your biggest part and turn it. Is it as fast as before? Also tell me every word or button you did not understand.

## K. Moving the view, clicking, tips (new, about 5 minutes)
1. **Edit > Settings**: choose the mouse of the program you know best (Fusion, Bambu Studio or Blender). Turn, shift and zoom, also while you point at a corner of
   the part. It turns around the spot under the mouse, never tilts, and never gets lost.
2. On a part with holes, move the mouse over the middle of a hole, then over its rim: the label says "Hole, ..." and then "Rim of the hole, ...". Click both.
   Where things lie behind each other, press **Space** a few times and click, or right-click for the list.
3. Start a sketch and draw a circle. Click inside it: the area is picked. Click its line: the line is picked. Press Esc, then **P**, and click two points: the bottom bar
   shows the keys that help.
4. Rest the mouse on some tools, also in the menus. Then press **Ctrl+F** and type "round the corners" or words of your own. Which words did not find the tool?
5. Press **F1**, search for "hole" and give it a key that another tool has. You are warned first. Use it, try the new key, then **Reset All Keys**.

## L. The new layout (new, about 5 minutes)
1. New part. All tools stand at the left, in the groups Sketch, Create, Modify, Inspect and Print. Click **Sketch** and choose Top: now only the sketch tools are there. Draw a
   rectangle, click **Finish**, then **Extrude** it by 10 mm.
2. Open **Hole** or **Move**. Its sizes lie beside the tools, over the view. Drag that panel by the dots at its upper edge, close it and open another tool: it opens where you left it.
   A double click on the dots puts it back.
3. Click a face: the Inspector opens below the history. Click beside the part: it closes. The part must not jump. Then double-click a few steps in the history: each one opens.
4. Click **On a Face**, choose the top of the part, draw a circle on it, finish, and click **Cut** (new): the shape is taken away, and the step is called "Cut 1".
5. **View > Tools on Top** shows layout A with the same tools. Work with it a little, then click it again to come back to B. Which one do you want to keep?

## M. Printer list (new, about 5 minutes)
1. **Tools > Check for Printing**, then choose your printer in the list **Printer:** at the top. Is it there, and is the size right? Tell me each model you miss.
2. New part: a plate of 300 x 250 x 40 mm. Check it for the **Bambu Lab A1**: "44 mm too wide", and it fits on another side. Choose the **A1 mini**: it is too big in
   every way, and the row says by how much. A bar of 300 x 10 x 10 mm fits the A1 when it is turned.
3. Click **Size, Nozzle and Limits...** and set the nozzle to 0.6: the thinnest wall and the smallest hole change. Type another wall and change the nozzle again: your wall stays.
   **Use Suggested Limits** takes it back.
4. Choose **Custom size**, set the bed to Round and type a size. **View > Show on the Printer Bed** shows a round bed. Click **Add to My Printers...** and give it a name; then try
   **Rename...** and **Delete...**.
5. Choose your own printer, tick **My default printer**, choose another one, close the program and open it again: yours is chosen. Which words did you not understand?

## N. AI helper: holes from a sentence (new, about 5 minutes)
1. Make a plate (Sketch, a rectangle, Extrude). Type in the line at the top: **add a 5 mm hole in each corner**, and press Enter. The first time it asks whether to switch the AI on: read it,
   then click **Switch It On**. A card shows what it understood and asks how deep and how far from the edges. Do the four corners light up?
2. Answer on the card and press Enter **twice, quickly**. The Hole panel opens with four holes on the part, and nothing may be made yet. Then click OK. Ctrl+Z takes all four back in one step.
3. Type **drill a 3 mm hole here, 4 mm deep**, press Enter and click a place on the part. Is the hole where you clicked?
4. Type **hollow it out**, then **make the plate 15 mm thick**. It must say plainly that it can't do that yet, and which tool does it.
5. Now type three wishes for holes your own way, typing mistakes included. Tell me the sentence each time it made something else than you meant, or asked something silly.

## O. AI helper, second version (needs the test copy moved to the newest commit first)
1. On a plate, type **4 holes for #8 screws in a row, through**. Choose which way it runs and **Spread them evenly**. Four holes show, nothing is made yet. Press OK, then Ctrl+Z.
2. Type **a 5 mm hole 20 mm from the left edge and 10 mm from the front edge, through**. Is it at the right place?
3. Type **a countersunk hole for a #10 screw in the middle, through**. The panel shows Countersink and #10.
4. Type **a hole in the middle with a recess for the bolt head**. It must ask for the size, not guess it.
5. Type two wishes of your own and tell me what went wrong.

## P. Newest things in one go: holes, edges and touching shapes (needs the test copy moved to the newest commit of `ai-edges` first)
1. Make a plate (a rectangle of 60 x 40, Extrude 10). Type **round the top edges 2 mm** in the line at the top. The Fillet panel shows four rounded edges, and nothing is made yet. Press OK, then Ctrl+Z.
2. Type **4 holes for #10 screws in a row, through**. Answer the questions. Are four holes in the preview where you want them? Press OK.
3. Type **chamfer the bottom edges 1 mm**. It must ask whether the edges of the holes are meant too. Choose the outer ones.
4. New part: draw two rectangles side by side that touch, and Extrude them. Both must be there.
5. Type two wishes of your own about holes or edges, and tell me the sentence each time it was wrong or asked something silly.
