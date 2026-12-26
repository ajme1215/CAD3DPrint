# AI helper: type what should change, and see it before it happens

**State (2026-12-25, branch `ai-edges`): three versions are built.** Holes; then rows, named edges, US screws and room for the screw head; then round and slanted edges.
The first two were reviewed by fresh eyes, the third (edges) was not. Open: the owner's click tests N, O and P in `docs/CLICK_TESTS.md`, and the owner's ten sentences, which wait
for the owner to correct what the local model misread. The sections below are in the order they were written, so older ones speak of later parts as not built.

## What the owner gets
A line to type in, for example "add a 5 mm hole in each corner". Then:

1. A card says what was understood, word by word: "5 mm = width of the hole", "each corner = 4 corners of the top face", which light up on the part. It asks for what is missing:
   "How far from the edges to the middle of the hole?" and "How deep?", with **All the way through** as a button. If it is not clear which face is meant, it asks for a click on it.
2. When nothing is missing, the normal **Hole** panel opens, filled in, and the four holes show on the part. Every number can still be changed there.
3. **OK** makes the holes, in one undo step. **Cancel** changes nothing.

It works without internet. The AI runs on this computer, as for the drawings, and is off until it is switched on.
**Good to know:** the holes stay where they were put. If the plate gets bigger later, they do not move with the corners. That can come later.

## The idea: the AI fills in an order form, the program does the work
The AI only turns one sentence into a small form: *what* (hole), *sizes* (5 mm), *where* (each corner), *which side* (not said). It never sees or moves geometry, never
calculates and never presses OK. Finding the corners, checking the sizes, the preview and the holes are ordinary code, the same as when the tool is used by hand.

| Way | For | Against |
|---|---|---|
| **A. Fill in the normal tool panel (chosen)** | same preview, checks and undo as by hand; wrong things can be corrected in place | one change at a time; changing an existing size has no such panel |
| B. The AI writes steps straight into the part | several changes at once | needs its own preview, checks and undo; a mistake is harder to see |
| C. The AI writes a small program that runs | can do the most | can do anything, also harm; cannot be checked. Ruled out |

## Rules
1. **No size is ever made up.** A size in the form must be a whole size in the sentence, with its unit, or it counts as missing. A piece of one does not count: "15 mm" does not say "5 mm".
2. **No word is dropped in silence.** The card shows the sentence and what each part of it was taken for. Words that were not used are listed ("not understood: except the front left"), and
   nothing opens until the owner answers. Some words always stop it, for example *except, only, half, countersunk*. Ordinary code checks this, not the AI. An "and" stops it too, except in
   "8 wide and 12 deep", which is still the same hole; so does "not", except in "not through, 8 mm deep". Small typing mistakes are read as the word that was meant ("hoels", "teh").
3. **What is missing is asked for**, all on one card. A suggestion is a button with its reason, never filled in silently. The panel cannot show an empty size (it would open with 3.4 mm and
   10 mm deep), so it opens only when the card is complete.
4. **Preview first, always**, and OK is a press of its own: the Enter that sends a sentence or an answer must never reach the panel.
5. **One command, one undo step**, named after what was made ("Helper: 4 holes, 5 mm"), because a size may still be changed in the panel.
6. **What it cannot do, it says**, and names the tool that does it by hand. It never does "something similar".
7. **Local only.** The model answers on `127.0.0.1`. The sentence and the names of the steps go to it, not the sizes of the part, and nothing is kept in a file.
8. The geometry kernel does not know about the AI (`test_cad_core_has_zero_ui_or_ai_imports`).

### Sizes and numbers
| Typed | Meaning |
|---|---|
| 5 mm, 5,5 mm, 1/4", 1 1/2 in, 5 millimeters, half an inch | a size. The last two are not read by the boxes today and have to be added |
| 5 | in the unit of the part, and the card says so: in a part in inches that is 127 mm |
| M3, a 3 mm screw | a screw: a 3.4 mm hole it passes through. The card says so. The list goes from M2 to M8; M10 is refused |
| 1/4 (in a part in mm) | 1/4" or 0.25 mm: the card asks |
| 4 holes, four holes | a count. It must be the number of corners that were found, or the card asks |
| 4 1/4 inch holes | could be four holes or one size: the card asks |
| 5 by 20 slot | not possible: it says so |

## Where things are (ordinary code, no AI)
- **Side:** "top" is the top as shown on the screen, also after Lay Flat. If only one flat face looks that way, it is used and lit up. If there are several (an angle bracket, a block on a plate), the
  program asks for a click. A face that was clicked before counts for "here", or when no side is named; if it does not agree with the sentence, the card asks.
- **Each corner:** the corners of the outer edge of that face that point outwards; a rounded or beveled corner counts as the one it was made from. The card says how many there are and
  lights them up. If there are not four (a plate with a notch has six), it asks.
- **Refused:** a hole that does not start on the face, or two that would fall together. **Said on the card or in the panel:** a wall thinner than the limit from Check for Printing, and how many walls
  "all the way through" goes through.

## Starting, waiting, stopping
- The model starts with the first sentence (seconds), stays for the next ones and stops after a few idle minutes, when the program closes, and always before a drawing is read: only one fits on the
  graphics card.
- While it works: "thinking", with Cancel and a time limit. If the part was changed meanwhile, the answer is dropped.
- Model not downloaded (1.6 to 5.8 GB): the download window that exists already opens, only when the owner clicks.
- **Two switches** with a warning each, one for drawings and one for the helper, sharing the download. Who agreed to drawings has not agreed to this.

## First version: holes, and nothing else
In each corner, in the middle, at a clicked point; plain or for a screw M2 to M8. Then a click test. After that, one at a time, each with its own click test: round and bevel edges; hollow out;
change a size (this needs a small preview of its own, "10 -> 15 mm", because today a changed size is written at once).
(Before the second version:) **Holes in a row, and a hole measured from one edge,** were understood but not made: the line says how to do them by hand. The owner's list of sentences names both, so they are the first to add; the
owner wants them after the click test.
Later, if the owner likes it: pins and blocks, text, threads, copies, Move / Rotate, holes that follow the corners, two changes in one sentence.
Not planned: whole parts from a sentence, speech, a chat that remembers. Undo stays Ctrl+Z.

## Can the model on this computer do it? A small trial, 2026-12-24
32 made-up sentences, with the two models that are already downloaded for the drawings. The trial was thrown away.

| | first try | second try | sizes made up |
|---|---|---|---|
| Qwen3-VL 8B | 12 of 32 | 29 of 32 | 8, then 0 |
| Qwen3-VL 4B | 12 of 32 | 28 of 32 | 9, then 0 |

- "First try" leaves out one badly chosen field; counted with it, only 5 and 6 were right. The second try had a shorter form, a better question, 13 worked examples, and no sizes of the part.
- In the first try it took "4 mm" from the hole that was already there. That is why rules 1 and 7 are there.
- In the second try it still missed "here", "open at the top" and "remove the rounding", and took "corners" for "edges". The second half of "... and round the top edges 2 mm" was lost, which
  the count above does not show. That is why rule 2 is there.
- Time on this computer: about 0.6 s for a sentence, 3 to 11 s for the very first one.
- **Not known yet:** real sentences (I wrote both the examples and the test, so expect worse), changing a size by the names a real part has, other languages, the small 2B model, a computer without a
  graphics card.

## Step 2: the score (2026-12-24)
Made-up sentences (`tests/helper_sentences.py`), asked with `scripts/try_helper.py`. **Asked** is a question, or a "no", more than was needed. **Wrong** is a hole that was not typed.

| | set A (75) | set B (75) | set C (40), **asked once, unseen** | C after its fixes | all 190 now |
|---|---|---|---|---|---|
| Qwen3-VL 8B | 74 right, 1 asked | 71 right, 4 asked (63 before the fixes) | **30 right, 10 asked, 0 wrong** | 33 right, 7 asked | 178 (94%), **0 wrong** |
| Qwen3-VL 4B | 73 right, 2 asked | 68 right, 7 asked (61 before) | **30 right, 10 asked, 0 wrong** | 33 right, 7 asked | 174 (92%), **0 wrong** |

- **The owner's rule (2026-12-24): an extra question is OK, a wrong hole is not; after three real tries write down the score and go on.** Two tries were made. The honest number for new
  sentences is the 30 of 40: the other columns were fixed for the sentences they are counted with.
- 7 of the 10 that asked in C are trick sentences ("three of the corners", "6 to 8 mm", "nearly goes through"): stopping is right there, but the order also held a value that only the card
  puts right, so they do not count as right.
- Known, and left: "5 mm hole through both walls" asks about "both walls"; "deep hole, 30 mm" asks about "deep"; a tiny hole "..., 1 mm" at the end is sometimes asked about.
- A sentence takes 0.2 to 0.4 s. Not tried: without a graphics card, and the 2B model (not downloaded).
- **The owner's ten sentences** are in a private note that only the local 8B model has read. They are tested exactly as typed once the owner has corrected the reading, and nothing is tuned to them.

## Step 7: the fresh review (2026-12-25)
**The "0 wrong" above only held for the sentences in those sets.** A fresh subagent found ordinary sentences that made a wrong hole without a question, with both real models: "a hole 3 in diameter"
(read as 3 inches), "in one of the corners" (all four), "on the right in the middle" (the top), "in the middle of the 40 mm wide plate" (a 40 mm hole). In all of them the model was right or had
left the size out; the ordinary code after it made the mistake. All are fixed and are tests now (`test_what_is_not_clear_is_asked`), and the Hole panel says which words became which size.

| after the fixes | A (75) | B (75) | C (40) | D (40), new traps, **asked once, unseen** | all 230 now |
|---|---|---|---|---|---|
| Qwen3-VL 8B | 74 right, 1 asked | 70 right, 5 asked | 33 right, 7 asked | **32 right, 8 asked, 0 wrong** (33 after one fix) | 210 (91%), 0 wrong |
| Qwen3-VL 4B | 73 right, 2 asked | 67 right, 8 asked | 33 right, 7 asked | **32 right, 8 asked, 0 wrong** (33 after one fix) | 206 (90%), 0 wrong |

Set D was written by the same author as the checks, so a sentence nobody thought of can still go wrong. The preview and the words in the panel are what catches it.
- Also fixed: a side clicked earlier counted after it was no longer lit; "There is no material there" could not be answered by clicking; an answer in the wrong box was taken; a hidden part got
  holes; the model stayed on the graphics card when the program was killed; looking up the graphics card held the window up; a stop in the moment before the model's process existed was lost.
- **Not changed, with the reason:** "4 holes of 3 mm in each corner" stays four holes, one in each (16 would be very unusual, and the preview shows four). Stopping a model that hangs can hold the window
  for up to 2 seconds (a normal one takes under 0.1).
- **Open:** on Windows the model still stays when the program crashes; nothing of this was tried on Windows or with the 2B model.

## Second version (2026-12-25): rows, named edges, US screws, screw heads
The owner asked for these after the ten sentences. The same rules hold: what is not said is asked, the Hole panel shows the preview, OK is the owner's.
- **Row:** how many, how far apart (or the button "Spread them evenly") and which way it runs. Without an edge it goes through the middle of the side. One row only; a grid is refused.
- **From named edges:** "20 mm from the left edge and 10 mm from the front edge". With one edge only, it asks for the other way. Left, front, top are as seen on the screen. An edge that is slanted, missing or
  there twice is asked about.
- **US screws** #2 to 1/4", also in the Hole panel (close, normal, loose). Sources are in `hole_standards.py`. No tap drills: they depend on the thread.
- **Room for the head:** counterbore ("recess for the head") and countersink. With a screw the usual size is filled in and named; without one it is asked. A #12 has no standard recess: asked. "Slanted rim" only
  offers the size as a button. "A recess" alone is asked: for the head, or a hole that does not go through?
- **Code:** `assistant/phrases.py` (words), `order.py` (questions), `places.py` (places). The question to the model is unchanged.
- **Score at that time (too kind, see the review below):** set E (41 new sentences, asked once, unseen): 8B 35 right, 6 asked; 4B 34 right, 7 asked. After one fix, 4B on all 271: 241 right, 30 asked. 8B on A, B, C: 176 of 190 right.
  8B was not asked D and E again after that fix.
- **The owner's ten sentences** (provisional, texts and answers only in the private folder): both models before: 8 asked, 2 refused. After: 9 asked, 1 refused. None wrong, no size guessed, none complete without a question.
- **Ideas only, not built:** (1) "Surprise me" / "Swiss cheese": the owner types how many, the smallest and largest size and the wall between holes; the program draws places with a number that can be typed again, so the same
  picture comes back; a button "Another one"; only places that pass the checks for walls. (2) A part of a width ("three quarters of the way over"). (3) "gimme" and sentences about something else ("make sure ...").

## The review of the second version (2026-12-25)
Five fresh reviewers looked at everything between `print-tools` and `ui-polish`; each problem was confirmed with a failing test first (`tests/test_helper_review_*.py`, `test_layout_review.py`, `test_view_review.py`).
- **The scores above were too kind.** "Asked" also counted sentences where a wrong value stood on the card behind another question. Those are now counted as **risky**: only a careful look at the card or the preview shows them.
- **Fixed in the helper:** a second hole in the sentence ("and one more ...", "two of them countersunk") is reported; the depth of a recess is not taken for the depth of the hole; every question can be answered; left and
  right on the back of the part are asked ("From the back / From the front"); thickness is measured under the whole hole; an answer waits while something is being typed elsewhere; Cancel never waits for the model.
- **Fixed elsewhere:** Extrude left shapes out in silence when they touched each other (two squares side by side made one), and a hole that touches the rim came out wrong or not at all. An open tool, a size that is being
  typed and a changed unit are no longer lost on closing. Zoom and fit look at the open sketch too. An edge under a thin plate, or the wall of a wide hole, is no longer picked by mistake.

- **A sixth reviewer checked the fixes** and found more (`tests/test_fix_review.py`): touching shapes drawn with the Line tool were still lost; "hole in the middle, hole 10 mm from the left" still made one hole in silence;
  "equally big" was read as spread evenly; Finish dropped a refused size such as 0. All fixed. Then 2,800 random sketches (no wrong volume) and 24,000 random sentences (no wrong order without a question).

## Third version (2026-12-25, branch `ai-edges`): round and slant edges
"Round the top edges 2 mm", "chamfer all edges 1 mm", "fillet this edge 3 mm". The Fillet or Chamfer panel opens filled in, with its preview.
- **Which edges:** all, around a side ("top", "the top and bottom", "this side"), where two sides meet ("the top left edge"), the upright ones, or the one that is clicked. "Corners" and just "the edges" are asked.
- **Never in silence:** rims of holes and inner corners are asked about ("Only the 4 outer edges / All 6 edges"); another number of edges than typed is asked; after "except" or "but not" the whole question which edges is asked;
  a chamfer of "45" without a unit is asked (45 degrees is how it is made anyway).
- **Code:** `assistant/edges.py` (words, questions, which edges), `cad_core/modeling/edge_sides.py` (which edges are sharp and stick out). The question to the model is unchanged; it only says that it is about edges.
- **Not there yet:** two sizes in one sentence, a part of a side's edges, "the rim of the hole" by words (it asks for a click). On a part with more than 200 edges, "all edges" takes about a second.

| all sets, 320 sentences | right | asked | risky | wrong | set F (16 traps, unseen) | set G (33 about edges, unseen) |
|---|---|---|---|---|---|---|
| Qwen3-VL 8B | 286 (89%) | 14 | 20 | **0** | 8 right, 1 asked, 7 risky | **32 right, 1 asked** |
| Qwen3-VL 4B | 282 (88%) | 18 | 20 | **0** | 8 right, 1 asked, 7 risky | **32 right, 1 asked** |

F was made of what the review had found, so it is hard on purpose. "0 wrong" holds for these sentences only: look at the preview before OK.

## How it was built (steps 3 to 6, 2026-12-24)
- `cad_core/modeling/face_outline.py` finds the corners, the middle and the side; `assistant/places.py` turns an order into points or a question; `assistant/engine.py` runs the model;
  `ui_desktop/helper_card.py` is the line and the card; `ui_desktop/helper_mode.py` joins them and opens the Hole panel.
- **When no side is typed or clicked, it is the top**, if only one flat face looks up; the card and the panel say so.
- **Enter:** when the panel opens, the focus stays in the line, where Enter does nothing now. In the panel and the view an Enter counts only after one second, and never while the key is held down.
- The model stops after 5 idle minutes. When a drawing is read, the helper's model is stopped first (`LlamaServerManager(gives_way=True)`); while one is being read, the helper says so.
- The line is always there, but for one case: a sketch is open in a window lower than 600 pixels, where there is no room for both and the line can do nothing.
- Tried in the real program with the real 8B model, real keys and mouse clicks: 4.3 s for the first sentence, about 1.3 s for the next ones (another program was using all processor cores).

## Steps, one commit each, with tests
1. The form and its checks (rules 1 and 2, the table of sizes), without model and window.
2. The question to the model, and about 150 sentences with the right answers. The owner's own sentences are kept apart and never used to improve the question. Tried with 8B, 4B, 2B, and
   without a graphics card. **Go on only if** at least 90% are right, **and** no wrong one could open the panel with a wrong size, place, side or count without the card showing it.
3. Finding places. Tests: plate, L shape, notch, rounded corners, round plate, angle bracket, block on a plate, open box, tunnel, after Move and Lay Flat.
4. Starting, waiting and stopping the model; the second switch.
5. The line and the card. Test: one Enter, or two quick ones, never press OK.
6. Holes from the sentence to undo. The Hole panel has to open clean (today it takes over circles of an unused sketch), take a clicked point, and give the undo step its name.
7. A fresh review, then the owner's click test. Stop there until the owner has answered.

## What the owner decides
1. ~~May I build the first version (holes only)?~~ Yes (2026-12-24).
2. ~~Where is the line?~~ Always at the top of the window, so that no key has to be remembered (2026-12-24).
3. Ten sentences the way the owner types them: given on 2026-12-24 as a private handwritten note. **Open:** the owner corrects what the local model misread.
4. ~~Holes in a row and holes measured from one edge: in the first version, or after the click test?~~ After the click test. Until then the line says plainly that it cannot do them (2026-12-24).
