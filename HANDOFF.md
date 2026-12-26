# CAD3DPrint: handoff (state of 2026-12-26)

Welcome. **This round is yours to lead.** This file is written to be read once, from top to bottom, after `GEMINI.md` (the rules and who does what). When you reach the end you know what the program is,
where everything stands, what is weak, and what the owner hopes for. Older detail is in `docs/HISTORY.md`: search it when you want the reason behind something.

**This round:** you make the program sing. While you do, the owner works through the long list of click tests that is still open. When you say the round is done, Claude reviews it, tests it and
reports. Later the owner swaps the two jobs.

## 0. The project in one minute
A desktop CAD program for **small 3D printed parts**: draw a sketch, make it solid, check it, export it for the slicer. It can also read a hand-drawn sketch with sizes, and
change a part from a typed sentence, with an AI that runs only on the user's own computer.

**What the owner wants:** in the long run a full CAD program that is easy, looks professional and has many features, because the existing ones for this kind of work are
bad. It must be robust before it gets more features. It must work for people who are new to CAD, on normal home computers, and with **every** 3D printer. Windows first, Linux as a
bonus. It is not a woodworking program: the desk drawings in the history were only a test for reading sketches.

**Size:** about 100,000 lines of Python with the tests, 11,548 tests. Much of the test count is generated: about 7,700 are one click matrix.

## 1. Where everything is
- **GitHub:** `https://github.com/ajme1215/CAD3DPrint` (public). **The newest branch is `ai-edges`.** Start from it.
- Checked on GitHub on 2026-12-26: `ai-edges` contains every commit of every other branch there.

| Branch | What it is |
|---|---|
| `ai-edges` | **everything, newest.** New work gets a branch of its own that starts here |
| `ui-polish`, `print-tools`, `named-sizes`, `bracket-to-stl`, `claude/project-thread-rojqvr`, `wip-untested` | older stages, all contained in `ai-edges`; kept as backups. Build nothing on them |
| `main` | same code as `ai-edges` since 2026-12-26 (pull request 3). Changes only with the owner's OK |

- Draft pull request 1 is the old drawing studio branch. Its work is in `ai-edges` too, so it can be closed when the owner agrees.
- **On the owner's Linux computer:** `~/Projects/CAD3DPrint` with one `.venv`, and two work folders in `.claude/worktrees/`: `overnight` (on `ai-edges`) and `test` (the copy the owner runs; never change
  it while the program is open). From those folders Python is `../../../.venv/bin/python`. What is on that computer cannot be seen from GitHub: run `git status` and
  `git fetch` before you build on it, and never throw away changes you find there.
- **On the owner's Windows computer:** the project was not set up there yet as far as we know.
- **Only on the owner's computers, never on GitHub:** a private zip with the sketch photos, saved parts and settings, and the `backup/*` branches (`GEMINI.md` section 1).

## 2. Set up, run, test
Full steps for both systems are in `README.md`. In short, from a fresh clone (`git clone -b ai-edges https://github.com/ajme1215/CAD3DPrint.git`):

| | Windows (PowerShell) | Linux |
|---|---|---|
| Environment | `py -3.12 -m venv .venv` | `uv venv --python 3.12 .venv` |
| Install | `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` | `uv pip install --python .venv -e ".[dev]"` |
| Start the program | `.\.venv\Scripts\python.exe -m ui_desktop.app` | `.venv/bin/python -m ui_desktop.app` |
| **All tests** | `.\.venv\Scripts\python.exe scripts\run_tests.py` | `.venv/bin/python scripts/run_tests.py` |
| One file | `.\.venv\Scripts\python.exe -m pytest -v tests\test_units.py` | `.venv/bin/python -m pytest -v tests/test_units.py` |

- **Use `scripts/run_tests.py`** for all tests: about 4 minutes on 16 threads. The same tests in one process take about 45 minutes. `--jobs 4` for a computer with little memory. It
  prints nothing until it is finished.
- While you work, run only the test files that belong to your change; all tests before the commit.
- Tests need Tesseract with English. On Linux they also need `xvfb`, `xdotool` and (Debian, Ubuntu) `libxcb-cursor0` for the 25 real mouse tests (section 5, point 1).
  On a computer without a screen, set `QT_QPA_PLATFORM=offscreen` when you start single test files; `run_tests.py` does that itself.
- Tests open no window and never touch the user's settings (`tests/conftest.py`). `CAD3DPRINT_EXIT_AFTER_MS=2500` closes the real program by itself, for a quick start check.
- `test_sketch_solver_core` measures time: when it fails beside other work, run it alone before you believe it.
- Errors of the running program are in `logs/cad3dprint.log`.

**Last results:**
- 2026-12-25, the owner's Linux computer (Arch-based, Tesseract 5.5.6), reported by Claude Code: all 11,548 passed, also from a fresh clone.
- 2026-12-26, a fresh clone on a cloud computer (Ubuntu 24.04, Tesseract 5.3.4), same code (`f6262df`): **11,546 passed, 2 failed.** Both failures are in `tests/test_label_reading.py`
  (`test_golden_img_5991_holes_bottom_edge_and_depth_note`, `test_golden_img_5988_reads_with_a_hand_measured_outline`) and come back every time. They compare what Tesseract reads in handwriting. The
  likely cause, not proven, is the older Tesseract. Expect the same kind of difference on Windows (section 5, point 2).

## 3. Map of the code
Rule of thumb: the logic is in modules without a window, and `ui_desktop` shows it. Every file starts with a sentence that says what it does. A longer map is in `docs/HISTORY.md` section 3.

**How a part works:** `PartDocument` (`cad_core/modeling/document.py`) is a list of features in order. `rebuild()` runs through all of them and gives a `BuildResult` (shape, bodies, a status with
message or warning for each step). The file format `.cadproj.json` is that list. The window changes the document, calls `rebuild_document()`, then `_commit_document("name of the step")`,
which is one undo step.

| To change | Look in |
|---|---|
| Sketch: solver, constraints, dragging | `cad_core/sketch/solver.py`, `equations.py`, `drag.py`, `editor.py` (`SketchEditSession`) |
| Sketch: snapping, trim, offset, typed sizes | `cad_core/sketch/inference.py`, `modify.py`, `hud.py`, `tool_state.py`, `commands.py` |
| Extrude, Revolve | `cad_core/modeling/solid_ops.py` |
| Hole, screw sizes, does a hole fit | `hole_ops.py`, `hole_standards.py`, `hole_fit.py` |
| Fillet, Chamfer, picked edges found again | `operations.py`, `edge_refs.py` |
| Faces found again after a change | `references.py`, `face_picks.py` |
| Shell, copies, text, threads, move, measure | `shell_ops.py`, `copy_ops.py`, `text_ops.py`, `thread_ops.py`, `placement.py` + `moved_parts.py`, `measure.py`; feature classes in `tool_features.py` |
| Open Extrude / Hole / Fillet panel, without window | `feature_edit.py` (`SolidFeatureSession`); the other tools: `tool_edit.py` (`ToolSession`) |
| Names and formulas of sizes | `sizes.py`, `formulas.py`, `size_links.py` |
| Export and its checks | `print_export/exporters.py`, `validator.py` |
| Print checks, printers, Lay Flat | `print_export/print_checks.py`, `printers.py`, `better_side.py`, `cad_core/modeling/lay_flat.py` |
| AI helper: words, order, questions, places | `assistant/words.py`, `phrases.py`, `order.py`, `places.py`, `edges.py`; the model: `question.py`, `engine.py` |
| Paper sketch without AI | `sketch_ingest/pipeline.py`, `preprocess.py`, `vectorizer.py`, `label_ocr.py`, `ocr_dimensions.py` |
| Paper sketch with AI (Drawing Studio) | `vlm_harness.py`, `sketch_reader.py`, `blueprint.py`; special sheets: `bar_reader.py`, `corner_reader.py`, `panel_reader.py` |
| Sketch of a part that is not flat | `solid_reader.py` (asks), `solid_parts.py` (sizes and checks), `solid_builder.py` (builds) |
| Local model: download, start, settings | `sketch_ingest/local_ai/` |
| Main window | `ui_desktop/main_window.py`, with parts of it in `window_layout.py`, `tool_mode.py`, `stand_mode.py`, `pick_mode.py`, `tips.py`, `helper_mode.py` |
| 3D view, mouse, picking | `viewport.py`, `camera.py`, `mouse.py`, `view_cube.py`, `pick_rules.py`, `cad_core/sketch/model_picking.py` |
| Look, icons, names and keys of commands | `theme.py`, `icons.py`, `commands.py` |

**To add a tool that is a step in the history** (Text and Thread are good examples; look at commits `1eef791` and `f0649ca`):
1. The feature class in `tool_features.py`, with `to_dict` / `from_dict`; add it to `Feature` and `feature_from_dict` in `features.py` and to `_FEATURE_KINDS` in `document.py`.
2. Its geometry in a module of its own, and a step in `PartDocument.rebuild`. Raise `FeatureError` with a plain sentence when it cannot be built.
3. Its lengths in `sizes.py`, so they show up in the Sizes panel. Decide in `tool_edit.can_be_copied` and `moved_parts.py` what patterns and Move do with it.
4. The panel: `tool_edit.py`, `ui_desktop/tool_panel.py`, `tool_mode.py`. A row in `commands.py`, a picture in `tip_pictures.py`, an action in `_init_tips`, a button in `_build_part_tools`.
5. Tests: exact volume, save and open, undo, a changed earlier step, export with a closed mesh, the panel in the window.

**Traps that cost time before:**
- OpenCascade can **crash the whole program** in Shell, Fillet and Chamfer. Those run in a process of their own (`kernel_helper.py`). Do not call them directly.
- Faces and edges have no fixed numbers: an index is only valid for one build. Store `FaceRef` / `EdgeRef` / `FacePick`. When a face is not found for certain, say so; never take another one.
- Every place that edits a length has to end in `_commit_document`, or a formula stays although its number was typed over. A rebuild never writes lengths.
- Never call `FeatureTreeWidget.refresh` from an `itemChanged` signal of the same tree: Qt crashes.
- With a scaled desktop, VTK uses display pixels and Qt uses larger ones. Place things over the 3D view with `CadViewportWidget.widget_point`.
- VTK needs X11 on Linux; `app.py` switches Wayland to XWayland.
- Lay Flat is not a step in the history. It only says how the part stands for print checks, STL and 3MF; STEP stays as drawn.
- Only one model fits on the graphics card: the helper's model stops before a drawing is read.

## 4. What works
Built and covered by tests on Linux. **"Tried by the owner" is the stronger statement**, so it is listed apart.

| Area | Built | Tried by the owner |
|---|---|---|
| Sketching with constraints, dimensions, trim, patterns | yes | yes, good |
| Extrude, Cut, Revolve, Hole, Fillet, Chamfer, Shell, Mirror, patterns, Offset Plane, Measure | yes | yes, good |
| Print checks, Text, Threads (M4 to M30) | yes | yes, good on screen; **nothing was printed** |
| Sizes panel, names and formulas | yes | not reported |
| Lay Flat, Move / Rotate, list of 52 printers | yes | not reported |
| New look, mouse presets, picking, tips, layout with tools at the left | yes | not reported. Before this work the owner said the program felt "janky" |
| AI helper: holes, rows, screws, round and slanted edges from a sentence | yes | not reported |
| Export 3MF, STL, STEP; save, open, undo | yes | partly |
| Reading paper sketches of flat parts | yes; handwriting is read much better with the local model than without | partly |
| Solid parts from sketches (box, cylinder, bent bracket, cone, pyramid, rim or hex head) | yes, after the user confirms the shape and sizes | partly; a retest is open |

AI helper on 320 made-up sentences with the 8B model: 286 right, 14 asked more than needed, 20 "risky" (a wrong value stood on the card behind another question), 0 made a wrong part. These sentences were
written by the same AI as the code, so real users will do worse. Details: `docs/AI_HELPER_PLAN.md`.

## 5. Not proven, and known problems
**Not proven**
- **Windows: nothing newer than 2026-12-07 was ever run there**: not the setup steps, not the tests, not Tesseract, not the local model, not the new window. This is the biggest gap, because Windows is the product.
- No printed part. The gap of the threads (0.2 mm) is a guess until an M8 bolt and nut are printed.
- The code for edges (`assistant/edges.py`, `cad_core/modeling/edge_sides.py`) was not reviewed by fresh eyes.
- Local AI on a computer without a good graphics card, the 2B model, and other people's sketches.

**Known problems**
1. `scripts/run_tests.py` counts a **skipped** test as not passed. So it cannot end well on Windows (at least 27 tests are skipped there on purpose) or on a Linux without `xvfb` and `xdotool`. One way: count
   skipped tests apart and name them, and still fail on failed or missing ones.
2. Two tests of handwriting depend on the version of Tesseract (section 2, last results). Find out which versions pass. Do not loosen the tests to make them pass; if the versions really
   read differently, tell the owner the choices (name a needed version, or bring Tesseract with the program).
3. Two rectangles of different height that touch in one sketch: neither can be picked by its area. Extrude makes both.
4. A hole that comes out of a side by a hair is not always reported (5 of 1,900 random parts).
5. One random sketch of six shapes gave a Revolve with 1.4% too much volume. No smaller example was found.
6. An export holds one body; the program names the ones it leaves out.
7. A fillet on a copy in a pattern stays in its place when the spacing changes. A fillet on the bottom edge of a blind hole is lost, with a message, when the hole changes.
8. After a crash or power cut there is no recovery file.
9. On Windows the local model keeps running when the program crashes.
10. Without AI, a hole within about 5 pixels of the outline of a paper sketch can be lost, and handwriting is often misread; doubtful sizes are marked.
11. Alt+F4 can be given to a tool as its key; Ctrl+Alt+E is the euro sign on some keyboards.
12. `main_window.py` is large (3,800 lines) and has an older and a newer way to open tool panels.
Smaller and older ones: `docs/HISTORY.md` section 5.

## 6. Your round: make it sing
**The goal in one sentence:** somebody who has never used a CAD program makes a part they are proud of, and nothing on the way feels clumsy, slow or confusing.

You choose what to do and in which order. This is what we know, as a start:

**How it feels.** The owner once called the program "janky". Moving the view, picking things and finding help bothered them most, and they like how Photoshop explains its tools. All three were rebuilt since, and the owner has not
judged the result yet. Use the program yourself, as a beginner would, from an empty part to the exported file, and look for every place where it hesitates, jumps, surprises or uses a word nobody knows.

**A solid base.** These make everything after them easier:
- Set it up and run all tests on your computer. If that is Windows, it is the first run ever of the new work, and very valuable: fix what breaks and correct `README.md`.
- `scripts/run_tests.py` and skipped tests (section 5, point 1); the two handwriting tests (point 2).
- The code for edges, `assistant/edges.py` and `cad_core/modeling/edge_sides.py`, which nobody but its author has read.

**Bigger things the owner wants.** The direction is decided; the design is yours:
- More for the AI helper: hollow out, change a size ("make the plate 15 mm thick"), pins and blocks, text, threads, copies, holes that follow the corners.
- Several parts in one project, and opening STEP and STL files.
- Advanced shapes: sweep (a bar around a bend) and loft. A sweep also makes the "allen wrench" sketch possible, which is refused today.
- Drawings on paper: PDF and DXF.
- Smaller wishes: chamfer with two distances, export of all bodies, a recovery file.

A few things done really well are worth more than many half done: the owner puts "robust" before "more".

**While you work**
- Make your own branch from `ai-edges`, for example `agy-work`, in a folder of its own. The owner tests in another folder with the version from before your round, so you do not get in each other's way.
- The owner's test results will come in as a letter and a number, such as "K3: ...". **A to P are the parts of `docs/CLICK_TESTS.md`**; S (paper sketches), T (the owner's sentences), X (the basics), R (slicer and print) and W
  (Windows) are only in the owner's private list, so ask for the text of the step. Check first if your version still has the problem. What the owner runs into goes before new ideas.
- Only the owner can do these: print an M8 bolt and nut (for the thread gap), pick the layout to keep (tools at the left, or on top), say which words of their ten test sentences the local model misread, and name their exact printer model.

**When the round is done**
1. All tests have run, your branch is pushed, and a pull request into `ai-edges` is open.
2. The pull request says in plain words what is new, what you tried yourself, what you are not sure about, and where the reviewer should look hardest.
3. New click tests are in `docs/CLICK_TESTS.md`, and this file is up to date.
4. Tell the owner. Then Claude reviews and reports, you fix what you agree with and answer the rest, and the owner decides about the merge.

## 7. The other documents
| File | Use it for |
|---|---|
| `docs/CLICK_TESTS.md` | the owner's step-by-step tests. Add one for everything new |
| `docs/AI_HELPER_PLAN.md` | rules, limits and scores of the AI helper. Read it before you change `assistant/` |
| `docs/PRINT_TOOLS_PLAN.md` | print checks, text, threads, Lay Flat, Move, printers: rules and reasons |
| `docs/NAMED_SIZES_PLAN.md`, `docs/SOLIDS_PLAN.md` | names and formulas; solid parts from sketches |
| `docs/HISTORY.md` | the old, long handoff: reasons, reviews, older limits |
| `docs/OVERNIGHT.md`, `docs/SESSION_LOG.md` | old. Hand tests of the first tools; how the drawing studio began |

**When you finish a piece of work:** update sections 1, 2, 4, 5 and 6 here by changing the text, keep this file under about 20 KB, and move older detail to `docs/HISTORY.md`.
