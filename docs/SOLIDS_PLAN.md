# Sketch to solid part: say what it is, confirm, then build

**State (2026-12-23): steps 1 to 5 are built, see "Progress" at the end.** What came before it is done (`138bc96`): the program no
longer builds a part from guessed sizes, and it refuses a sketch it does not understand.

**Why:** the Drawing Studio can only build flat outlines. A bent bracket became a flat plate and a pyramid became a slab.

## How it works for the owner
1. You add a photo. The local AI names the object and lists the sizes it reads, using the drawing and the words on the page ("4 Sided
   Pyramid", "Hex Head Pin", "in inches").
2. A form shows: "This looks like a bent bracket", the sizes read, and empty boxes for the missing ones. You can pick another shape or
   correct any size.
3. Build stays off until every box is filled and the sizes fit together. No defaults.
4. Normal code, not the AI, builds the part from sketches and features, so every size can be changed later in the history.

## What gets built, in this order (one commit each)
1. **The form, and the question to the AI.** Flat parts go on to the Drawing Studio as they do now.
2. **Box and cylinder**, each with an optional hole, through or to a depth. Covers `bushing`.
3. **Bent bracket from several views:** two legs, width, thickness, holes in each leg. Covers `Bracket`.
4. **Cone and pyramid.** A pyramid takes its height or its sloped edge: a 30 mm base with 30 mm edges is 21.2 mm high. The CAD core needs
   one small new operation for the pointed top.
5. **Last: cylinder with a rim or a head**, round or hexagonal. Covers `BushingWithRim` and `hexHeadPin`. The owner wants it, but it only
   starts after steps 1 to 4 work on the owner's real sketches.

## What the sketches leave out, so the form will ask
- `Bracket`: strip width, material thickness, where the holes are, inside bend radius (0 = sharp).
- `allenWrench`: both leg lengths and the bend radius (for later, see below).
- `pyramid`, `bushing`, `BushingWithRim`, `hexHeadPin`: nothing was seen to be missing.

## Not in this round
- `allenWrench`: needs a bar swept round a bend, which the CAD core cannot do yet.
- `boxWithThreadedHole`: two parts on one page, with real threads.
- Until then both are refused, not guessed.

## Checks
- Made-up sheets for every shape, plus the owner's seven sketches read by the real local model. **Only the local model reads the photos**
  (rule in `GEMINI.md`, command in `docs/HISTORY.md`, section 0). They stay out of git. No more sample sketches will be asked for.
- Each part is compared with its exact size and volume, and its STL must be closed.
- Flat parts must keep working as they do now.
- Risk: the 8B model may name a shape wrongly. That is why the owner confirms before anything is built.

## Progress
The sizes read from the owner's sketches are not written here, because this repository is public. They are in
`Sketch Pics/solid_reading_results.md` in the main project folder, which git ignores.

**Step 1, the form and the question to the AI (built 2026-12-23).** Files: `sketch_ingest/solid_reader.py` (two questions: what is it, which
sizes), `solid_parts.py` (kinds, sizes, checks), `size_text.py`, `ui_desktop/solid_form.py`; made-up sheets in `tests/solid_sheets.py`.
- Real model on the owner's sketches: `Bracket`, `pyramid`, `bushing`, `hexHeadPin`, `allenWrench` and `boxWithThreadedHole` are named right.
  `BushingWithRim` is called a bent bracket, which the owner has to correct in the form.
- Choices: the form opens by itself only if the AI names a part that is not flat, or if it says "flat" and the sketch cannot be read as flat.
  Otherwise there is the "Choose Shape..." button. "Thread" or "tapped" on the page means "something else": no plain hole is made of it.
- The AI's number is used only if it stands in the text the AI copied. A page without a unit is said to have none.

**Step 2, box and cylinder (built 2026-12-23).** `sketch_ingest/solid_builder.py` makes an ordinary part: base sketch, extrude, and a hole from the
hole tool on the top face, which follows the face when the height is changed.
- Real model on `bushing`: named right, and every box gets a size. One label was given for two boxes (outer diameter and hole depth), so the
  form marks both to be checked.
- Choices: "Hole" starts unanswered, so a hole is neither added nor left out without being said. The hole of a box goes into its top. For a hole
  in another side, type the sizes as if that side were the top. The place of the hole is always asked for ("Put the Hole in the Middle" fills it in).
- Two different sizes read for one box leave it empty and name both. Sizes over 2 m are refused, because then the units are usually wrong.

**Step 3, bent bracket (built 2026-12-23).** One L sketch seen from the edge of the strip, extruded by the strip width, plus one hole feature per leg on
the inner face of that leg. The holes follow their leg when a length or the thickness is changed.
- Real model on `Bracket`: named right, inches found, both legs read. The hole size it gives is nearly as big as a leg, so it is probably misread;
  the owner has to check it. Strip width, thickness, bend radius, number of holes and their places are asked for, as expected.
- Choices: leg lengths are outside lengths. Bend radius 0 is sharp inside and outside; otherwise the outside radius is the inside radius plus the
  thickness. Up to 4 holes per leg, all of a leg with one diameter, measured from the outside corner and from the side of the strip.
- A bend cannot be added later by changing 0 to a radius (the sketch has no arcs then): use Fillet, or build it again.

**Step 4, cone and pyramid (built 2026-12-23).** The one new operation in the CAD core is an extent for Extrude, "To a Point": the tip is over the
middle of the outline, which must be a circle or made of straight lines. It is also in the Extrude panel.
- The form shows a drawing with lettered lines (A straight height, B corner edge or slanted side, C and D up the middle of a face) and asks which line
  has the size. That question always starts unanswered; what the AI thinks is only a hint next to it. The resulting height is shown before Build, and
  a slope too short to reach a tip is refused.
- Real model on `pyramid`: named right, inches found, base side read. It gave the slope size for a corner edge and for the middle of a face at once, so
  the question to the owner is needed.
- Choices: pyramids have a base with four sides. One size read for the base fills only the width; "The Base Is Square" copies it. The part keeps the
  straight height as its size, not the slope: changing the base later does not change the height.

**Real sketches after step 4:** `Bracket`, `pyramid` and `bushing` get the right shape.

**Better reading (2026-12-23), before step 5.**
- `BushingWithRim` is now named right. Two reasons for the wrong name: the cut around the drawing, made for flat outlines, threw away
  its faint lines and labels, so the question about the object now gets the whole page; and the question did not say what a round part
  looks like in several views.
- On made-up sheets with rough lines and mostly without words, 72 of 93 names were right before, 88 of 93 after. Half of a cut
  bushing drawn alone is still taken for a strip.
- Sizes that cannot fit each other are marked in the form, with the reason. A 9 in front of a fraction gets the hint that it may be a Ø.
  Nothing is corrected by itself. The local model still reads such a Ø as a 9.
- To try a changed question on the real model: `tests/solid_sheets.py` and `tests/more_solid_sheets.py` (`rough_photo` makes a sheet harder).

**Step 5, cylinder with a rim or a head (built 2026-12-23).** The rim or head lies on the print bed (z = 0) and the round part goes up from it.
- The form asks three things that sketches leave open: round or hexagon (and if the hexagon is measured between flat sides or between corners),
  whether the length includes the rim or head, and the hole (none, through, to a depth from the rim, to a depth from the other end). The whole
  length is shown before Build.
- The length in the history is the one that was typed. If it is over everything, a thicker rim leaves the whole length alone; if it is
  without the rim, a thicker rim makes the part longer.
- Real model: `BushingWithRim` and `hexHeadPin` open this form. On both, some sizes land in the wrong box; those boxes are marked and Build
  stays off until they are corrected. On made-up sheets nearly all sizes land right.
- Left out: a rim that is not at the end, a rim at both ends, real threads, a countersunk or domed head.
