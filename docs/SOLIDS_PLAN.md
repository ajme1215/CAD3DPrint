# Sketch to solid part: say what it is, confirm, then build

**State (2026-12-23): planned, nothing built yet. Start when the owner says so.** What came before it is done (`138bc96`): the program no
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
  (rule and command in `HANDOFF.md`, section 0). They stay out of git. No more sample sketches will be asked for.
- Each part is compared with its exact size and volume, and its STL must be closed.
- Flat parts must keep working as they do now.
- Risk: the 8B model may name a shape wrongly. That is why the owner confirms before anything is built.
