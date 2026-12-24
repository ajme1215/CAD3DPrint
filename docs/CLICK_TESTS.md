# Open click tests (start here)

Last updated 2026-12-24. All of them can be done in the test copy, which is at `aa8c2ef` on `named-sizes`:

    cd ~/Projects/CAD3DPrint/.claude/worktrees/test && ../../../.venv/bin/python -m ui_desktop.app

Report what is wrong by its letter and step, for example "B3: ...". Older hand tests (parts A to E there) are still open in `docs/OVERNIGHT.md`.

## A. Bracket and rim, again (after the first click test)
1. Open the sketch `Bracket` (Ctrl+Shift+I). Both hole sizes should be empty, with the reason shown.
2. Fill in the rest and build it with one hole in the lying leg, near the end, measured from the corner.
3. Shorten that leg past the hole. The row of the hole should say Warning or Error, with the distance that fits. The hole does not move.
4. Build it again with the hole measured from the end, then shorten the leg. The hole should follow, without a warning.
5. Open the sketch `BushingWithRim`, correct the orange boxes, answer the questions and build it.

## B. Sizes panel
1. Build any part and click the **Sizes** tab next to the Inspector.
2. Double-click a value and type another size, also a fraction with a unit. The part should follow.
3. Type something impossible, such as a hole wider than the part. Nothing should change, and the reason shows in red below the table.
4. Shorten a bracket leg until its hole reaches the end. The change is made, with an orange warning.
5. Press Ctrl+Z a few times. Each press should take back one size.

## C. Names and formulas
1. Build a bracket with holes in both legs. In the **Sizes** tab select the Diameter of one hole, click **Name This Size...** and call it `bore`.
2. In the Formula box of the other hole type `bore * 2`. Change `bore` at the top of the table. Both holes should change.
3. In the Formula box of `bore` itself type `bore + 1`. It should be refused, with the reason.
4. Open the panel of the hole with `bore * 2` and type a plain number for its diameter. The Sizes tab should say "was bore * 2", and
   **Follow the Formula Again** should bring it back.
5. Press Ctrl+Z a few times, then save and open the project again. Names and formulas should still be there.
