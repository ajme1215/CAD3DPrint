# Named sizes: change one number, the whole part follows

**State: the owner has said yes; all steps are built and a fresh review is worked in; the owner's click test is next** (`cad_core/modeling/sizes.py`, `formulas.py`, `size_links.py`,
`ui_desktop/sizes_panel.py`; `test_sizes`, `test_ui_sizes`, `test_formulas`, `test_size_links`, `test_named_sizes_review`).
A fresh subagent has challenged the plan; its points are worked in.

## What the owner gets
- A **Sizes** panel with every length of the part in one table: where it is used, its name, its formula and its value. Any of them can be changed there.
- A length can get a name (`wall`), and other lengths can use it: `wall`, `wall * 2`, `width / 2 - 3 mm`.
- Change `wall` once and every place that uses it changes, in one undo step.
- A part without names works as before, and older files open.

## Rules
1. **The features keep plain lengths.** Names and formulas are stored beside them in the document: `(feature id, size) -> formula, last value`.
2. **Formulas** know numbers, fractions (`1 1/2`), mm, cm and inches, names, and `+ - * / ( )`. Own small parser, never Python's `eval`. `width * width` is refused.
   A number without a unit that is added to a length gets the unit of the part when it is typed.
3. **Values are written only from the Sizes panel**, never in a normal rebuild. Otherwise a number typed elsewhere would be silently put back, and the
   preview of an open panel would jump.
4. **A number typed over a formula wins** and ends the link of that size. The panel shows "was `height`" and can link it again. Rounding differences
   (0.000001 mm) and unchanged boxes do not count as typing.
5. **Every change is tried on a copy first.** If something that worked now fails, or a size becomes zero or less, nothing changes and the message says
   why. New warnings, such as a hole over an edge, are shown but allowed.
6. **The panel is locked while a sketch or a feature is open.**
7. Names and formulas are part of undo, save and load. Deleting a feature or a dimension deletes its links, because feature ids are used again.
8. **Names:** letters, digits and `_`; not a unit, not `d1`. Names that lead back to themselves are refused, with the way round in the message
   (`wall` uses `gap`, `gap` uses `wall`). Renaming changes every formula. A name in use cannot be deleted.
9. Suppressed features get new values too, but they cannot be tried out; the message says so.
10. An older version of the program opens the file, but loses names and formulas when it saves. If a loaded size does not match its formula, the panel says
    so and changes nothing.

## Steps, one commit each, with tests
1. The Sizes panel with plain numbers: all lengths in one table, tried on a copy, one undo step. Useful by itself.
2. Formulas and names, without a document.
3. Names and formulas in the document: save, load, undo, clean-up, writing the values, noticing typed numbers.
4. In the panel: "Name This Size", formula column, rename, delete, "Use a Plain Number".
5. Show "= name" next to linked sizes in the Inspector, the feature panels and the sketch table.
6. Brackets from the sketch form: one name for the hole diameter of a leg if its holes are two features (some from the corner, some from the end).
7. A fresh review, then the owner's click test in mm and in inches.

## Not in this round
Typing formulas outside the panel, angles, counts of patterns, functions, rules with "if", tables of variants, sizes shared between files.
