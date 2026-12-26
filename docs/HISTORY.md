# CAD3DPrint: history and older detail (do not start here)

> **Start with `HANDOFF.md` in the main folder.** This is the complete handoff as it was on 2026-12-25, moved here unchanged apart from this box when the
> handoff was made short. Use it to look something up: search it for a file, a tool or a commit. Where the two differ, `HANDOFF.md` is
> right. "START HERE", "next" and "waiting" below mean the state of that day. Section numbers such as "HANDOFF 5.4" in the code
> mean the sections here.
> Known to be out of date below: New, Open and closing the program do ask about unsaved work now (`_may_replace_part` in `main_window.py`).

# The handoff of 2026-12-25

A standalone, deterministic Windows parametric CAD app for 3D printing: Python 3.12, OpenCascade (OCP) B-Rep kernel,
SciPy 2D constraint solver, PySide6 (Qt 6) + VTK desktop GUI, and an OpenCV + Tesseract paper-sketch importer.
**Local AI is allowed across the whole program, cloud AI never** (owner's decision, 2026-12-22; replaces the old "zero AI" rule). AI runs only on the user's computer (`llama-server` on `127.0.0.1`), the internet is only for model / runtime downloads, and the geometry kernel (`cad_core/`, `print_export/`) stays deterministic with AI assisting on top. Drawing-ingest AI is off until enabled after a warning, then stays on until turned off in Settings; OpenCV + Tesseract is the non-AI fallback. Standing rules are in `GEMINI.md` (summarized in `CLAUDE.md`); this file is the current
state, the code map, known issues and the roadmap.

## START HERE (2026-12-25)
This section is enough to go on. Everything below it is detail and history; where the two differ, this section is right.

**The program:** draw a sketch, make a solid part, check it, export it for the 3D printer. Python 3.12, OpenCascade, Qt (PySide6), VTK. It is mostly for small printed parts.

**Newest branch: `ai-edges`.** It contains all the work of every other branch except the old commits named under "Not on GitHub". `main` is much older and must not be
touched without the owner's OK, so clone with `-b ai-edges`. Setup for Linux and Windows: `README.md`.

**Before you change anything:**
- Rules: `GEMINI.md` (all AI tools) and `CLAUDE.md`. The most important ones: AI only on the user's own computer, never in the cloud. `cad_core/` and `print_export/` never import AI or window code. All tests pass before
  a commit, and no test is weakened. No commit or push without the owner's word; never rewrite history, never force a push.
- **Private photos:** a hosted AI (Claude, Gemini, any other) never opens the owner's photos (`Sketch Pics/`, `ScreenshotsExcludeFromGithub/`, `10Holes*`), not even a crop. Only the local model reads them. They, and new sizes read
  from them, never go into git: the repository is public. Before a push, check every new commit for photos, private files and such sizes.
- All tests: `python scripts/run_tests.py` with the Python of `.venv` (**11548 passed** on Linux, about 4 minutes on 16 threads; it checks its own count). Quick look at one file: `python -m pytest -v tests/test_units.py`.

**What works** (tested on Linux):
- Sketching with constraints and dimensions; Extrude, Cut, Revolve, Hole (metric, and US #2 to 1/4"), Fillet, Chamfer, Shell, Mirror, patterns, Offset Plane, Text, Thread, Move / Rotate, Lay Flat, Measure.
- Sizes panel with names and formulas; undo everywhere; save and open; export as 3MF, STL and STEP; print checks and a list of 52 printers.
- Reading a paper sketch, without AI (Tesseract) or with the local model; it asks for each size that is not written.
- The AI helper line: holes (also in a row, from an edge, for a screw, with a recess or slanted rim) and round or slanted edges from a typed sentence. It shows a preview, asks what is missing, and never makes up a size.
  On 320 made-up sentences: 8B 286 right, 14 asked, 20 risky (a wrong value stood on the card behind another question), 0 wrong. How it is built: `docs/AI_HELPER_PLAN.md`.

**What is open:**
- **The owner's click tests** in `docs/CLICK_TESTS.md`: P first (the newest things), then N, M, L, K, J, H, I and the older A, B, C, E.
- **Nothing since the first phases was tried on Windows:** setup, tests, local AI, Tesseract, start of the program.
- The code for edges (`assistant/edges.py`, `cad_core/modeling/edge_sides.py`) was not reviewed by fresh eyes.
- Small known problems: (a) of two touching rectangles with different heights, neither can be picked by its area in a sketch (Extrude makes both). (b) Holes that come out sideways by a hair: 5 rare cases in 1,900 random
  parts are not said. (c) One random sketch of six shapes gave a Revolve volume 1.4% too large; it could not be made smaller. (d) Alt+F4 can be given to a tool as its key, and Ctrl+Alt+E is the euro sign on some
  keyboards. (e) "All edges" on a part with more than 200 edges takes about a second. (f) Old code that could go: the older tooltips and key constants in `main_window.py` and `tips.py`. Older ones: section 5.
- Waiting for the owner: which layout to keep (click test L), and whether the reading of their ten test sentences was right. Never tune the helper to those sentences, and keep them out of git.
- Ideas, not built: random holes ("Swiss cheese"), "surprise me" (`docs/AI_HELPER_PLAN.md`).

**What is next, in this order:** 1. what the owner reports from click test P. 2. A first run on Windows with the steps in `README.md`; correct them. 3. A fresh review of the code for edges. 4. The other click tests. 5. With the
owner's OK, merge `ai-edges` into `main`.

**Not on GitHub:** the owner keeps a private zip (`CAD3DPrint-private-<date>.zip`) with the photos, results of the local model, saved parts and settings. Unpack it on the new computer and put `Sketch Pics/`,
`ScreenshotsExcludeFromGithub/` and `10Holes.jpg` into the project folder; git ignores them. It also holds `old-branches.bundle`, the two `backup/*-before-cleanup` branches: **never push those**, they
have sizes from private sketches in them. AI models are downloaded again (`README.md`).

**Paths below:** the older text speaks of the owner's Linux PC, with work folders in `.claude/worktrees/` (`overnight` is on `ai-edges`, `test` is the copy the owner runs) and one `.venv` in the main folder
(`../../../.venv/bin/python` from there). In a fresh clone there is just the project folder and its `.venv`. Move the test copy only when the owner says the app is closed.

## 0. Cold-start checklist (older detail)
1. Read `GEMINI.md` (hard rules) and this file.
2. Run the suite and confirm the baseline (START HERE has the fast command): `.\.venv\Scripts\python.exe -m pytest -v` → **`11548 passed`** expected (branch `ai-edges`; `ui-polish` has 11443) (~7.7k of them are the generated click matrix).
   The generated sets (`test_sketch_click_matrix`, `test_sketch_random_actions`) carry the `slow` marker:
   `-m "not slow"` gives a quick check while iterating (814 tests, 7688 deselected), but the full `pytest -v` is what must pass before a commit.
   In one process the full run takes about 45 minutes, because every window a test leaves open slows the next ones. `python scripts/run_tests.py`
   runs all of them in several processes in about 4 minutes and checks that none was left out.
   All pass on Linux with Tesseract 5.5.6 since the number of a label is read apart from its unit (branch `text-reading-fixes`,
   2026-12-22; before, 3 OCR photo tests failed there). Not run on Windows or with other Tesseract versions yet.
3. **Only the local model reads the owner's sketch photos** (owner's rule, 2026-12-23). A hosted AI (Claude, Gemini or any other) never opens
   them: no photo, crop, cleaned-up copy, or screenshot that shows one. This covers `Sketch Pics/` and `ScreenshotsExcludeFromGithub/` in the main
   project folder (both git-ignored, never commit them). Look only at the text and numbers the local model gives back, and draw a made-up sheet
   when a picture is needed. From the `overnight` folder, with `$PHOTO` set to the file:
   ```
   ../../../.venv/bin/python - "$PHOTO" <<'PY'
   import sys
   from PySide6.QtCore import QCoreApplication
   QCoreApplication.setOrganizationName("CAD3DPrint"); QCoreApplication.setApplicationName("CAD3DPrint")  # finds the AI settings
   from sketch_ingest import DrawingIngestHarness, missing_sizes, not_understood_reason
   b = DrawingIngestHarness().ingest(sys.argv[1])
   print("refused:", not_understood_reason(b) or "no", "| missing:", [m.what for m in missing_sizes(b)])
   print([(d.kind, d.raw_text, d.provenance) for v in b.views for d in v.dimensions])
   PY
   ```
4. **How it got here.** On 2026-12-25 the owner's night list was done: rows, named edges, US screws, recess and slanted rim (`ui-polish`); a review by five fresh subagents, its fixes checked by a sixth (`09e71fe`, `d55db25`;
   `docs/AI_HELPER_PLAN.md`, "The review of the second version"); round and slanted edges (`ai-edges`). The same day everything was pushed and tried from a fresh clone on Linux.
   **The state before that (2026-12-24):** The newest branch is **`ui-polish`** (made from `print-tools`: print checks, text, threads, Lay Flat, Move / Rotate), checked out in `.claude/worktrees/overnight`. It sits on
   `named-sizes`, which has a review of everything since `main` with its fixes (§1), and that sits on `bracket-to-stl`. The branch `named-sizes` itself is not pushed
   after `674f6b5`, but `print-tools` contains all of it. `print-tools` and `ui-polish` were pushed as backups on 2026-12-24 with the
   owner's OK. **Rule for pushes (owner, 2026-12-24): sizes that are already public on GitHub do not need the owner's OK again. Only photos, private files or new
   sizes from their sketches do.** Check every unpushed commit for those first. Pushing itself still needs the owner's word; normal push only, never `main`. See what is still
   local with `git log --oneline ui-polish --not --remotes=origin`. **First comes what the owner reports from `docs/CLICK_TESTS.md`** (parts H to N are open), fixed before
   anything new. **Text and threads are built and reviewed too** (`docs/PRINT_TOOLS_PLAN.md` parts 2 and 3).
   **Lay Flat and Move / Rotate are built and reviewed** (2026-12-24, parts 4 and 5 of that plan; click tests H and I are open). The owner's click tests of parts D, F and G
   were good. **UI polish: the basics are built** on `ui-polish` (orbit, zoom, gliding, view cube; nothing cut off; light and colors; one style, plain words), criticized by a fresh
   subagent and fixed; click test J. **Then the owner's three first wishes** (they "bug me most"): moving the view (mouse presets like Fusion, Bambu Studio,
   Blender), clicking (inside is the face, near the rim the rim; labels; Space for the next thing), tips (cards, key hints, tool search, shortcuts that can be changed);
   built, click test K. **The layout: the owner picked B on
   2026-12-24 ("lets start with b and save the a somewhere to flip back and look later").** B is built and the default: tools with icon and name down the left side, the history at the
   right, the Inspector / Sizes / Printing / Sketch panels only while they are needed, the sizes of an open tool in a panel over the view. **A is kept** as a switch in the same program,
   **View > Tools on Top**, and as the picture `docs/mockups/mockup_A.png`. Click test L asks which one to keep. "Combine" in the mockups does not exist as a tool and was left out; **Cut** is new (Extrude set
   to cut, key X). A fresh subagent criticized the layout (12 findings); fixed: a double click on a step missed because the Inspector slid in under the mouse, heights
   of panels were forgotten, Cut took the sketch of the holes and called itself Extrude, loose panels got lost when the layout changed, Finish / Cancel cut off at 2x, names of the
   constraints gone in a small window, and more. **Left as it is:** (1) the panel of an open tool lies over a part of the view, as in mockup B; it can be dragged, stays there for the next
   tools, and a double click on its upper edge puts it back. (2) When the history is closed, the view gets narrower as soon as the Inspector opens. (3) The X of the Inspector closes it
   only until the next click on a face or step. (4) In a very small window (about 960 x 540) the constraints may show only their signs, with the name in the tip card. (5) Not tried: Windows,
   a real graphics card, the owner's screen, a part with very many triangles in this layout. For tests with a real mouse: in Xvfb here the mouse stays inside 1280 x 1024
   pixels, however big the screen was asked for; move the window so that the target is in there.
   **The printer list is built and reviewed (2026-12-24):** 52 printers by name, any size, round beds, own printers, a default, nozzle and limits, and by how much a part is too big. Rules, sources and
   what the review changed: `docs/PRINT_TOOLS_PLAN.md` part 6. Click test M is open. **AI helper (`docs/AI_HELPER_PLAN.md`): the first version (holes only) is built**, steps 1 to 6: a line at the top, a card, the filled-in Hole panel. A fresh review found sentences that still made a wrong hole; fixed (plan, step 7). Click test N is open. The second version (rows, named edges, US screws, heads) and the third (edges) came on 2026-12-25. The owner's ten sentences are in a private photo (`10Holes*`, git-ignored; only the local model reads it) and are tested as typed
   once the owner has corrected the reading; never tune to them. Nothing is
   **merged into `main`**; merging needs the owner's OK. The main project folder
   is still on the older `holes-and-edges`. The worktree has no venv of its own: run `../../../.venv/bin/python` from there.
   - **Test copy:** the owner runs the app only from `.claude/worktrees/test` (detached; start:
     `cd ~/Projects/CAD3DPrint/.claude/worktrees/test && ../../../.venv/bin/python -m ui_desktop.app`). Move it to a new commit
     (`git -C ../test checkout --detach <commit>`) only after the owner says the app is closed, or when they sleep.
   - **Running list of goals (owner, 2026-12-23):** 1 test copy and backup push; 2 three reviews of everything since `23a0eb1`, with fixes;
     3 better reading; 4 step 5 of `docs/SOLIDS_PLAN.md` (rim and hex head); 5 plan for named sizes on a new branch `named-sizes`.
     Never touch `main`. After the push of goal 1, push nothing.
     - **1: done.** The unpushed commits were cleaned of sizes read on the owner's sketches (owner's OK), checked and pushed as a backup. The commits from
       before are in the local branches `backup/*-before-cleanup`: **never push those**. Pushing needs the owner's word each time.
     - **2: done** (`28867fc` form and sizes, `353e679` geometry and history). §1 "Reviews of the solid parts" has what was left out.
     - **3: done** (whole page for the naming question, better question, sizes that cannot fit are marked; numbers in `docs/SOLIDS_PLAN.md`).
     - **4: done** (rim, round and hex head, `8b0ba99`; review fixes `af4b936`). Left as it is: a fillet on the bottom edge of a blind hole is lost, with a
       message, when the hole changes; a hexagon head must be wider between its flat sides than the round part.
     - **5: built and reviewed** on the branch `named-sizes`, pushed as a backup (`docs/NAMED_SIZES_PLAN.md`). The click test is open;
       the state of each step is at the top of the plan.
     - **The owner's first click test** is worked in (`c781a68`, §1). The retest is open.
     - **Test copy:** at the newest commit of `ai-edges` (moved on 2026-12-25 with the owner's OK): click tests A to P. Ask the owner before moving it again.
   - **Waiting for the owner:** which words of the ten sentences were misread, and the click tests in `docs/CLICK_TESTS.md` (P the newest things, N the AI helper, M the printer list, L the new layout, K moving the view, clicking and tips, J the new look, H Lay Flat, I Move / Rotate; then the older A bracket and rim, B Sizes panel, C names and formulas, E what the review changed), and the rest of the hand test in
     `docs/OVERNIGHT.md` (parts A to E). Fix what is reported there first.
   - What the local model read on the owner's sketches is in `Sketch Pics/solid_reading_results.md` in the main project folder (git-ignored, text only).
     No real sizes go into the public repo.
   - Do not ask the owner for more sample sketches. The desk sheets were only a reading test: build nothing more for them.
   - **Working with subagents:**
     - Branch every slice from the local `bracket-to-stl`, never from `main` or `origin/main`: those do not have this work. Check with
       `git merge-base --is-ancestor fdc1b88 HEAD` in each worktree. Agent isolation may start from `origin/main`, so make the worktrees by hand:
       `git worktree add ../<slice> -b <slice> bracket-to-stl`.
     - Give every agent the photo rule of step 3 in its prompt. It is not in `CLAUDE.md`.
     - `CLAUDE.md` says team mode merges into `main`. The owner said for the solid parts not to touch `main`: ask which branch to merge into.
     - 16 CPU threads for everyone: agents run only their own test files while building. One full run at a time. Only one model server fits the GPU.
     - `test_drag_frame_time_budget_on_connected_sketch` can fail when other tests run beside it. Run `test_sketch_solver_core` alone before
       believing it.
     - Helpers in the main project folder, `Sketch Pics/tools/` (git-ignored): `runtests.sh` (full suite in about a minute, from a worktree; `JOBS=6` for
       less load), `server.py` (keeps the local model up), `real.py <file names>` (what the app reads on the owner's sketches, text only). The click
       test for the solid parts is at the end of `Sketch Pics/solid_reading_results.md`.
5. **Older work (2026-12-22, night):** branches `text-reading-fixes`, `cad-stage-2` and `sketch-reading-frame-leg-front`, each on top of the one before, starting from
   `holes-and-edges`. Stage 2
   tools in the Solid menu: Measure, Mirror, Linear Pattern, Circular Pattern, Shell, Offset Plane. Waiting for the
   owner's hand test. Choices, limits and click tests: **`docs/OVERNIGHT.md`**. What the branches stand on:

   The branch **`holes-and-edges`** (2026-12-22) joins two finished pieces of work, and
   each waits for the owner's hand test. It is on GitHub only as part of `bracket-to-stl`:
   - **Phase 3B run 2** (hole wizard; fillet / chamfer on picked edges), merged from `origin/wip-untested`: §4 "Hand-test
     checklist — Phase 3B run 2".
   - The **Base Drawing Studio** (local AI drawing ingest, phases A to D) from `claude/project-thread-rojqvr`: **hand test on
     Windows** (real download, real GPU speed).

   Phase 3B run 1 (Extrude, Revolve, face sketches) was hand-tested, approved 2026-12-07 and is on `origin/main` (`17d8e9c`).
   If the owner approves run 2: push the branch. If the owner reports problems: fix them in small commits (suite green
   first), then hand test again. The next task is in step 4 above.
   Local AI help in the CAD section is allowed now but not designed yet: propose a design to the owner first.
   **Never commit to `main` or push it without the owner's approval.**

## 1. Current Status
- **Threads (2026-12-24, branch `print-tools`):** Solid > **Thread...** on a rod or in a hole, M4 to M30 coarse, with a gap. Rules, limits and what the review changed:
  `docs/PRINT_TOOLS_PLAN.md` part 3. Code: `modeling/thread_ops.py`, `ThreadFeature` / `RoundPick` in `tool_features.py`. Tests: `tests/test_thread_core.py`,
  `tests/test_ui_thread.py`. **Not tried:** Windows, a printed bolt and nut.
- **Text (2026-12-24, branch `print-tools`):** Solid > **Text...**, raised or cut, with a font in the program (`cad_core/fonts`, Open Font License). Part 2 of the same
  plan. Code: `modeling/font_outlines.py`, `modeling/text_ops.py`. Tests: `tests/test_font_outlines.py`, `tests/test_text_core.py`, `tests/test_ui_text.py`.
  The review also found that flat faces of chamfers, turned parts and mirrored copies looked into the part (`planes.outward_normal`).
- **Print checks (2026-12-24, branch `print-tools`):** Tools > **Check for Printing**. Too big for the printer, steep overhangs, thin walls, round holes too small.
  Every place is a row in plain words and is marked on the part. Rules, limits, what is not checked, and what two fresh reviewers changed:
  `docs/PRINT_TOOLS_PLAN.md` part 1. Tests: `tests/test_print_checks.py`, `tests/test_print_check_panel.py`.
  - **Chosen without asking:** common limits (220 x 220 x 250 mm, 0.8 mm, 45 degrees, 1.5 mm), remembered on the computer and not in the project; export is not
    blocked; the panel never says "ready to print"; no button on the toolbar, because it pushed the STEP export off it.
  - **Not tried:** Windows, and a real print to compare with.
- **Review of everything between `main` and `named-sizes` (2026-12-24, five fresh reviewers; every fix has a test that failed first):**
  - `e6e6bff` drawings, `1eeb4ac` lost work, `a52c6c2` export and Windows, `7ad2e79` geometry, `caabe60` window. The tests: `tests/test_*_review.py`.
  - **The kernel can crash the program** (Shell, and Fillet on some edges). Python cannot catch that. Shell, Fillet and Chamfer now run in a small helper
    process (`cad_core/modeling/kernel_helper.py`), which is started again after a crash and stopped after 30 seconds. In 75 crashes and 1,000 random fillets
    the program went on. Joining, cutting and Offset still run in the program itself: no crash was seen there.
  - Shell results are compared with the mesh that gets printed (`_is_shell`). Save and export write a new file first (`cad_core/files.py`).
  - **Left as it is:**
    - A fillet or chamfer on the rim of one copy in a pattern stays at that place. With another spacing it can sit on another copy. Following it needs a
      reference to the wall of that copy.
    - No recovery file after a crash or power cut: a new feature, so the owner's choice. The crashes found no longer need it.
    - The export holds one body only. It now says which bodies are left out; exporting all of them is the owner's choice.
    - A new sketch that takes the id of a deleted hidden one starts hidden.
    - Two ways to open, preview and close a panel (`tool_mode.py` and the older half of `main_window.py`), and three small writers of size texts. Joining them is
      a larger change without a visible gain now.
  - **Not tried:** Windows, and the real local model since the order of its questions changed in `e6e6bff` (the form is asked before the sizes).
- **Remote:** `https://github.com/ajme1215/CAD3DPrint.git` (public). On Windows the project was in `C:\Projects\CAD3DPrint`. Newest branch: `ai-edges`.
- **Phases done:** Phase 1 (core CAD engine, viewer, print export), Phase 2 (paper-sketch ingestion + review dialog),
  Phase 3A (interactive 2D sketching in the main window), **Phase 3A.5 (pro sketching UX)** and the **3A.5 hand-test
  fix round (owner feedback items 1–12, groups A–D)** — hand-tested and **approved by the owner on 2026-12-06,
  pushed to `origin/main`**; then the **paper-sketch label reading** (`12986a9`, §5 item 6) — hand-tested and
  approved by the owner on 2026-12-06, pushed.
- **Phase 3B run 1 (team mode) — hand-tested and approved by the owner on 2026-12-07, pushed:** step 0 `ec55b5b`
  (interface skeleton + pre-3B fixtures), slices S1 solid ops (`380e407`, `83ab483`), S2 face references + rebuild
  (`522e7cb`, `d81b73b`, `d1a0804`), S3 feature editing UI (`3fafff5`, `2edb190`), merge `e291c80`, then the
  integration tests + docs commit `17d8e9c`.
- **Phase 3B run 2 (team mode) — on `origin/wip-untested`, merged into `holes-and-edges`, awaiting the owner's hand test:** step 0 `823156b`
  (interface skeleton), slices S1 hole geometry (`e544fa8`), S2 edge references + picked-edge fillet / chamfer
  (`6c919f4`), S3 sessions (`a21e528`), S4 UI (`cf6ba40`), lead checkpoint `7a5cf36` (fixes + integration tests),
  merge `414290f`, S2 fix round 3 `6c919f4` (hole-rim fallback only for hole rims), then the docs commit.
- **Base Drawing Phase A (committed & pushed to `origin/main` as `2ccd345`):** updated project rules (`GEMINI.md`, `CLAUDE.md`, `README.md`, `HANDOFF.md`, `.gitignore`) and added GUI-free `sketch_ingest/local_ai/` (`catalog.py`, `hardware.py`, `downloader.py`, `runtime.py`, `settings.py`, `__init__.py`) plus offline tests in `tests/test_local_ai.py`. Zero new pip dependencies; `pyproject.toml` untouched.
- **Base Drawing Phase B (committed & pushed to `origin/main` as `f330f5b`):** enhanced `sketch_ingest/preprocess.py` (vertical ruled-line suppression, `detect_ruled_orientation_deg`, `rotate_image_cw`, `segment_candidate_views`), added `sketch_ingest/blueprint.py` (unified 2.5D + multi-view `DrawingBlueprint`, orthographic reconciliation, deterministic verifier, `IngestResult` adapter), added `sketch_ingest/vlm_harness.py` (4-stage Set-of-Mark VLM harness + zoomed-crop re-read + non-AI fallback adapter), exported via `sketch_ingest/__init__.py`, and added offline tests in `tests/test_drawing_blueprint.py`.
- **Base Drawing Phase C (committed & pushed to `origin/main` as `baf4ec4`):** added optional `corner_styles` + `_emit_profile_loop` fillet/chamfer arc/bevel rendering in `sketch_ingest/blueprint.py`, created GUI-free `sketch_ingest/design_variants.py` (V1–V4 variants, fastener clearance table, symmetry/wall-margin/thickness/fillet/chamfer suggestions, metrics, `VariantStudioBundle`), exported Phase C symbols in `sketch_ingest/__init__.py`, and added unit tests in `tests/test_design_variants.py`.
- **Base Drawing Phase D (finished 2026-12-22, waiting for the Windows hand test):** `studio_render.py`,
  `local_ai_settings_dialog.py`, `drawing_studio_dialog.py` and their wiring in `main_window.py` (started as `c17cb03`) are
  now tested (`tests/test_ui_drawing_studio.py`). Fixed on the way: editing a size no longer hides view conflicts
  (`recheck_blueprint_after_edit`), an analysis can be cancelled, a dropped model download resumes, and the thickness box
  says when the thickness is not on the drawing.
- **Real-model test of the drawing reader (2026-12-22, Linux, 4 CPU cores, no GPU, llama.cpp b13598):** the first design
  (one big form for everything) **failed** with the real Qwen3-VL 4B: 500 x 800 instead of 80 x 50, after 10 minutes. The
  reader was rebuilt in `sketch_ingest/sketch_reader.py` around two short questions per view, with hole positions, outline
  and width / height checked against the ink. With 4B it now reads every written size and all 4 holes on `IMG_5988`,
  `IMG_5991` and `IMG_5992` (1.5 to 2 minutes each on that CPU). A computer-drawn sheet with two views gave the right sizes
  too, after two more fixes. The recorded answers are kept in
  `tests/fixtures/qwen3vl_4b_answers.json`. **Not tested:** Windows, any GPU, the 8B model in the final reader, and photos other than these
  three. The in-app download works on the owner's Linux PC (8B files verified, 2026-12-22). In a trial of the same questions 8B was not better than 4B (it misread one label).
- **Long parts with notches (2026-12-22, from the owner's first own sketch: two pencil rails on plain paper, in inches):**
  that sketch first gave junk, because the notebook-line removal erased the long pencil lines. Now `extract_sheet_ink`
  (`preprocess.py`) only removes evenly spaced ruling, and `sketch_ingest/bar_reader.py` reads bars: the ink gives the
  cross lines, one question gives the labels, and `solve_chain` makes the sizes add up to the overall length ("9 1/4" that
  must be 19 1/4 is corrected and reported). Scribbled stretches are notches (`BlueprintView.sections`,
  `notch_depth_mm`), "x4" is `quantity`, and separate parts on a sheet are in `DrawingBlueprint.other_parts` with a
  "Part:" list in the studio. A notch is cut in 3D (`add_notches`) only once its depth is typed: it is never guessed.
  The owner's sketches are not in the repo (no permission from the person who drew them); `tests/test_bar_reader.py`
  draws its own sheet and uses label answers the real 4B and 8B models gave (8B places labels up to a tenth off).
  A crowded second sheet (two rails with eight cross lines each) added three things: `_place_labels` searches for the arrangement in
  which all labels agree with each other, a bar whose label places are made up is asked again in two halves, and the
  length of another part on the sheet decides when two arrangements fit equally well. 8B gets that sheet right. 4B misreads
  labels on it (5 for 3, 19 3/4 for 19 1/4), so its second rail comes out wrong, with notes: use 8B for such sheets.
- **Picture size and second looks (2026-12-22, first runs on a GPU: Radeon RX 7900, Linux, Vulkan):** run live, 8B got the crowded
  sheet wrong although the replayed answers were right. Cause: a flat strip 1024 pixels wide has about 270 picture tokens, and below
  1024 tokens Qwen3-VL makes label places up (llama.cpp warns about it). Rail strips are now sent with 1.2 megapixels
  (`LABEL_IMAGE_MP`), and the places are right with both models. Single labels are still misread now and then, so a doubtful result is
  asked again in halves and then at 2 megapixels (`is_doubtful`, `certainty`). Doubtful is also: a box finer than any written size, a box
  unlike its drawn width, or one unlike the boxes drawn the same. Replayed over 24 combinations of picture sizes for each of the four
  rails, 8B is right in 89 of 96. Live, both sheets are right with 8B (24 to 26 s a sheet). 4B still gets the crowded sheet wrong.
- **Desk tops that wrap a corner (2026-12-22):** `sketch_ingest/corner_reader.py` finds L-shaped lines inside each other (each line across meets one
  line down, on the miter), which leaves the dimension lines out. Both arms then are a chain of sizes that must add up (`solve_chain`).
  The result is a cut list: one part per board width, "make 2" when the arms are the same (a board turned over fits the other arm). A
  board is a `mitered_board` profile: long edge, width, and a short edge that follows from them, also after an edit. The owner's sheet
  reads right live with 8B (8 s, one question), and in all 30 replayed picture sizes with 8B and with 4B. `tests/test_corner_reader.py` draws
  its own desk. Small frame, leg and front view: next point.
- **Bracket sketch to STL** (branch `bracket-to-stl`, 2026-12-23, on top of `tools-hand-test-fixes`; waiting for hand test D in
  `docs/OVERNIGHT.md`): `sketch_reader.trace_steps` / `fit_steps` follow an L or stepped outline (turned upright, steps set to their written
  sizes) for both readers; a size that fits a step is not the thickness. The studio asks for a missing thickness (`send_to_3d`).
  Tests: `test_bracket_to_stl`. Known: the 3D part is built from one view only.
- **No part from guessed sizes** (branch `bracket-to-stl`, 2026-12-23): `sketch_ingest/blueprint.py` decides if a part may be built, for both
  readers and the studio. `not_understood_reason`: the shape is not known (outline open or not followed, drawn at an angle, a round part seen
  from the side, views of a part that is not flat; found by `sketch_reader.shape_problem`), so nothing is offered. `missing_sizes`: width,
  height, thickness and hole sizes that nobody wrote have to be typed. Ask it of the source drawing, not of a version (versions round
  guesses). There is no 10 mm default thickness any more, in "Import Sketch (no AI)" neither. Hole positions and steps that are not written
  are still measured from the drawing, and the studio says so next to the send buttons. Tests: `test_no_guessed_parts`.
- **Solid parts from sketches** (branch `bracket-to-stl`, 2026-12-23, waiting for the hand test): after the flat reading the local AI is asked what the
  object is and which sizes are written (`solid_reader.py`). If it is not flat, or not understood as flat, the form "What Is This Part?" opens
  (`ui_desktop/solid_form.py`); the button **Choose Shape...** in the studio opens it too, also without AI. Build stays off until every box is filled and
  the sizes fit (`solid_parts.py`). `solid_builder.py` builds box, cylinder / bushing, bent bracket, cone and pyramid from sketches and features.
  - Nothing has a default. Holes and the line a slanted size belongs to always start on "Choose..."; the AI's opinion is only a hint.
  - New Extrude extent **To a Point** (circle or straight lines, tip over the middle). Sketches, shells and fillets follow its flat slanted faces;
    the round side of a cone is not followed.
  - Known: the 8B model takes a bushing with a rim for a bent bracket, and mixes up a corner edge and the middle of a face.
  - To add a shape: `BUILDABLE_KINDS`, `_SIZES`, `_CHOICES` and `fit_problems` in `solid_parts.py`, a function in `solid_builder._BUILDERS`, a row in
    `PARTS` of `test_solid_builder`.
- **Named sizes** (branch `named-sizes`, `docs/NAMED_SIZES_PLAN.md`; tests `test_sizes`, `test_formulas`, `test_size_links`, `test_ui_sizes`, `test_named_sizes_review`):
  - `cad_core/modeling/sizes.py` lists every length and changes them all or nothing, on a copy first. `formulas.py` is a small parser of its own; no
    text is run as code. `size_links.py` holds names and links beside the features, in `PartDocument.size_links`, saved as `"sizes"` only if there are any.
  - Lengths are written only from the Sizes panel (`CadMainWindow._edit_sizes`), never by a rebuild. `_commit_document` calls `reconcile`: a length typed
    somewhere else wins, its link ends and is kept as "was ..." so it can come back. `load_document` calls `check_opened`; a file never changes lengths.
  - `reconcile` also ends the link of a length that does nothing now (the depth of a through hole). Undo keeps the `SizeLinks` object itself; files keep
    text, so `parse_formula` refuses a formula that would not read back the same (`read_formula`).
  - Not done: formulas typed outside the panel, angles, counts. A change rebuilds the part twice (once on a copy): 1.3 s with 62 features.
  - Every place that edits lengths has to go through `_commit_document`, or a link stays although its number was typed over.
- **First click test of the bracket** (owner, 2026-12-23; tests in `test_hole_fit` and `test_ui_solid_form`):
  - `cad_core/modeling/hole_fit.py` checks every hole of every part at each rebuild. If it touches or crosses an edge, breaks out at the side, goes through
    although it has a depth, or misses the part, its row says "Warning" with the largest (or smallest) distance that fits. The inspector shows the
    warnings of other rows too, and the status line names the rows. The hole is never moved.
  - A hole size that cannot fit is not filled into the form; the note says what was read and why. On a bracket the limit is half a leg.
  - Each bracket hole is measured from the outside corner or from the end of its leg. Those from the end are a feature of their own; their
    sketch has `SketchFeature.origin_ref`, the face its origin stays on. An older version of the program ignores that field.
- **Reviews of the solid parts** (2026-12-23): three fresh reviews; tests in `test_solid_form_review` and `test_solid_history_review`. The first
  build was right in about 2,300 random parts compared with separate formulas. Left as it is, on purpose:
  - Changing "Strip Width" of a bracket to Symmetric or Normal moves the body, not the holes: a sketch keeps its place from the origin, and
    moving it would change old files.
  - A fillet on a bracket's bend arc is lost when the radius or thickness changes, with a clear message (the arc's middle moves).
  - New, Open and closing the window still ask nothing about unsaved work (older than this; ask the owner). A new part from a sketch
    can be undone now.
  - Two outlines that touch in one sketch, drawn with separate corner points: one can get lost (older, in the profile finder).
- **Size box in a sketch** (branch `bracket-to-stl`, 2026-12-23, hand-test bug): on a scaled desktop (1.45x) the box with W / H went off the
  view. The mouse and VTK use display pixels, Qt widgets use larger ones: place widgets over the 3D view only with
  `CadViewportWidget.widget_point`. `HudWidget` changes sides at the borders. Tests: `test_ui_size_box`.
- **Picking and Shell** (branch `tools-hand-test-fixes`, 2026-12-23, on top of `sketch-reading-frame-leg-front`; not pushed, waiting for the
  hand test at the top of `docs/OVERNIGHT.md`): `cad_core/sketch/model_picking.py` picks the edge nearest to the pointer that can be seen, else
  the face under it (replaces `vtkCellPicker`). `cad_core/modeling/shell_ops.py` has a second way for open faces next to rounded edges,
  and remembers finished shells. Known: the sample pulley and the back of the bracket often cannot be shelled.
- **Frames, front views, boards side by side** (`sketch_ingest/panel_reader.py`, 2026-12-22): areas between the lines from the ink, sizes only
  when two looks of the model agree and they fit one drawing scale; everything else is flagged as not written. 3D drawings
  (`is_drawn_at_an_angle`) only get their sizes listed. Leg and front view read live with 8B; the small frame has no readable sizes.
  Details, limits and click test: `docs/OVERNIGHT.md`.
- **Tests:** **`9307 passed`** on `bracket-to-stl` (`test_sizes`, `test_formulas`, `test_size_links`, `test_ui_sizes`, `test_named_sizes_review`, `test_hole_fit`, `test_rim_review`, `test_solid_reading_checks`, `test_solid_form_review`, `test_solid_history_review`, `test_solid_reading`, `test_solid_builder`, `test_ui_solid_form`, `test_extrude_to_point`; made-up
  sheets in `tests/solid_sheets.py`). **`8594 passed`** on `tools-hand-test-fixes` (`test_model_picking`). **`8572 passed`** on `sketch-reading-frame-leg-front` (`test_panel_reader`). **`8557 passed`** on `cad-stage-2` (2026-12-22, Linux; stage 2 tools: `test_tools_core`, `test_tools_ui`). **`8506 passed`** on `text-reading-fixes` (2026-12-22, Linux). **8502 tests** on `holes-and-edges`, the merge of run 2 with the drawing studio work (2026-12-22, Linux: 8499 passed, the 3 known OCR
  photo tests failed as before; not run on Windows).
  **8356 tests** after the desk top reader, the Wayland start fix (`use_x11_for_the_3d_view` in `ui_desktop/app.py`: VTK needs X11
  windows) and the Feature History crash fix (2026-12-22, Linux: 8353 passed, 3 OCR photo tests failed as before; not run on Windows).
  **8315 tests** after the long-part work (2026-12-22, Linux: all passed but the 2 known `test_label_reading` ones). **8288 tests** with the Base Drawing Studio (2026-12-22, Linux: 8286 passed, the 2 known `test_label_reading` ones failed; not run on Windows yet). **`8328 passed`** after Phase 3B run 2 on its own branch (`test_hole_ops`, `test_edge_refs`,
  `test_feature_edit_run2`, `test_ui_run2`, `test_run2_integration`). **`8182 passed`** after Phase 3B run 1 (`test_solid_ops`, `test_face_refs`, `test_rebuild_3b`,
  `test_feature_edit`, `test_ui_solids`, `test_solids_integration`). **`8039 passed`** after the **hardening pass** (313 before it: + `test_sketch_click_matrix` ~7.7k generated cases, `test_sketch_random_actions`, `test_dimension_pick_pairs`, `test_crash_guard`, `test_review_fixes`). (286 after the fix round; the label-reading work added `test_label_reading` 27. 226 after 3A.5; the fix round added `test_handtest_fixes` 21, `test_sketch_commands`
  27, `test_ui_discoverability` 9, `test_import_drive_mode` 7, plus the ingest scoop-shim test). Usually ~15–21 s;
  during the fix round every full run took **4–5 min** (the slow process-launch state, §5 item 4).
- **Git history:** `dc863d0` initial, `3ff9b63` Phase 1, `b0aea56` / `590cc26` Phase 2 checkpoints, `621799d` Phase 2
  milestone, `ff193ab` docs, `583c6c4` Phase 3A, then the Phase 3A.5 checkpoints `a7c3e4e` (step 1: solver core +
  drag), `a0c32a1` (minimal conflict core), `ea67e69` (step 2: inference + HUD), `ec9c470` (step 3: tools / modify /
  constraints), `18bbe5d` (step 4: UI wiring), then the hand-test fix round `0562de3` (A: bugs 1–7), `abf5ce2`
  (B: layout 8–10), `b3e8fc9` (C: discoverability 11), `aca0b53` (D: dimension-driven import 12), `947d8bb`
  (HANDOFF) and the approval / roadmap HANDOFF commit, all pushed. History was rewritten once on 2026-12-05 to purge
  GPS photos (§5 item 3): the old ids `64cdc25` / `3c34dfa` / `40981d2` no longer exist, so any clone made before that
  must be re-cloned (or `git fetch` + `git reset --hard origin/main`).

## 2. How to Run
Setup for Linux and Windows: `README.md`. The commands here are for PowerShell in the project folder; on Linux it is `.venv/bin/python`:
```powershell
.\.venv\Scripts\python.exe -m ui_desktop.app        # desktop app (opens an empty part; samples: File menu)
.\.venv\Scripts\python.exe scripts\run_tests.py     # full suite, several processes (must pass before any commit)
.\.venv\Scripts\python.exe -m pytest tests\test_sketch_mode_core.py -v   # one file
```
- UI tests run offscreen (`QT_QPA_PLATFORM=offscreen` is set by the tests); no display needed. `tests/conftest.py`
  points `QSettings` at a temporary INI folder, so tests never touch the real user settings (Quick-tips flag).
- `-m ui_desktop.app` needed a `__main__` guard: before the fix round it printed a runpy warning and **exited without
  opening a window**. Smoke hook: `CAD3DPRINT_EXIT_AFTER_MS=2500` closes the app after 2.5 s (exit code 0).
- **Screenshots** for review go in `screenshots\` (gitignored; owner's request). Take them on the real Windows
  platform (offscreen has no fonts); `QWidget.grab()` shows the VTK viewport black (OpenGL surface).
- OCR needs the local Tesseract binary (auto-discovered; installed via scoop, see `GEMINI.md` §2).
- Fresh setup: `py -3.12 -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` (see `README.md`).

## 3. Architecture Map
Dependency direction: `ui_desktop` → `sketch_ingest` / `print_export` → `cad_core`. `cad_core` has no GUI imports;
everything with logic worth testing lives in GUI-free modules, and the Qt files are thin presentation + wiring.

- **`cad_core/`** — modeling engine and 2D solver (no Qt / VTK).
  - `units.py` — `Unit`, `Length`, `Angle`, `DocumentUnits` (canonical mm, exact 25.4 mm/in).
  - `modeling/document.py` — `PartDocument` feature tree, rebuild, `.cadproj.json` save/load.
  - `modeling/features.py`, `operations.py` — `SketchFeature`, `ExtrudeFeature`, `RevolveFeature`, `FilletFeature`,
    `ChamferFeature`, `BooleanFeature` and the OCP operations behind them.
  - `modeling/planes.py` — datum / face planes: `to_world` / `to_local`, `intersect_ray`, `camera_pose`,
    `from_planar_face`, `from_shape_face`.
  - **Solids (Phase 3B, GUI-free):**
    - `modeling/solid_ops.py` — `extrude_profile` (extent Blind / Through All / Up to Face / To a Point, direction Normal /
      Reverse / Symmetric as a span along the sketch normal, draft as ruled lofts between each loop and its in-plane
      offset; full circles are offset directly, never through `BRepOffsetAPI_MakeOffset`) and `revolve_profile`
      (Normal / Reverse / Symmetric, crossing-axis check).
    - `modeling/references.py` — `FaceRef` (feature id + role `end_cap` / `start_cap` / `side` / `revolve_start` /
      `revolve_end` / `fixed`), analytic face descriptors (`extrude_face_matchers`, `revolve_face_matchers`),
      `identify_faces` (face provenance of a build, lazy: `BuildResult.face_ref(i)`), `FaceMatcher.resolve` (moves a
      picked plane rigidly to where its face is now).
    - `modeling/errors.py` — `FeatureError` (a user-facing build failure; shown as is).
    - `modeling/document.py` — rebuild resolves face-linked sketch planes (written into `SketchFeature.plane`),
      `up_to_face`, revolve `axis_ref`; `FeatureBuildStatus.warning` ("Not following its face: …"); plain error
      messages (other exceptions are logged and summarised).
    - Stage 2 tools: `modeling/tool_features.py` (the feature classes), `tool_edit.py` (`ToolSession`, the open tool without GUI),
      `copy_ops.py` (mirror / pattern moves and copies), `shell_ops.py` (checked hollowing), `kernel_helper.py` (Shell, Fillet and Chamfer in a process of their own), `measure.py`, `text_ops.py`, `thread_ops.py`, `remember.py` (finished work of slow features), `face_picks.py` (a
      picked face found again after a change). An offset plane is a `FaceRef` with role `"plane"`.
    - `modeling/feature_edit.py` — `SolidFeatureSession` (create / edit an Extrude or Revolve on a copy of the
      document, preview, commit = one undo step, cancel = nothing), `axis_choices`, depth-arrow math
      (`drag_distance`, `arrow_hit`), `sketch_profile_anchor`, `describe_face_ref`. Run 2: also Hole / Fillet /
      Chamfer (`kind`), picked edges (`toggle_edge`, `add_face_edges`, `pickable_edge_indices`, `edge_labels`),
      click placement on a face (`set_placement_face`, `add_center_world`; the positions become a face-linked
      sketch inserted with the hole), presets (`apply_preset`, `preset_state`), `pick_shape()` (the shape the
      viewport shows and picks on), `missing_input()`.
    - `modeling/hole_standards.py` (run 2) — ISO metric M2–M8 presets: clearance close / normal / loose, tap
      drill, heat-set insert; counterbore / countersink seats (`hole_preset`, `preset_fields`, `preset_matches`).
    - `modeling/hole_ops.py` (run 2) — `build_hole` (revolved half-section tools at the sketch's circle centres
      and points; simple / counterbore / countersink, blind / through all, drill point), `hole_centers`,
      `validate_hole`, `describe_hole`. Holes that miss the body are skipped with a warning.
    - `modeling/edge_refs.py` (run 2) — `EdgeRef` (the two faces' `FaceRef`s + curve type + pick-time points /
      radius) and `resolve_edge_refs` (rules 1–4: both faces linked → shared edge; one face linked → matching
      curve on it, moved with the face, then — for a hole rim only — the concentric hole rim nearest in radius;
      geometry fallback; ambiguous = missing, never a guess), `edge_ref_from_pick`, `describe_edge_ref`.
  - `sketch/entities.py`, `constraints.py`, `solver.py` — sketch model and the bounded `least_squares` solver
    (`solve()`, `analyze_dof()`, `fully_constrained_entity_ids()`); `wire_builder.py` — sketch → OCP wires / faces.
  - **Shared sketch modules** (used by both the import dialog and sketch mode):
    - `sketch/draw_tools.py` — draw-tool click roles, grid / endpoint snapping, Shift H/V, rubber-band previews,
      arc / slot geometry. Re-exported by `sketch_ingest/editing.py`.
    - `undo.py` — generic `UndoHistory[T]` (100 steps): import dialog `EditHistory`, sketch session, document history.
  - **Sketch mode (Phase 3A, GUI-free):**
    - `sketch/picking.py` — `CameraState`, pixel ray → plane picking, mm-per-pixel, world → display.
    - `sketch/editor.py` — `SketchEditSession`: shapes → entities + auto constraints (`build_shape`), solve with
      rollback, dimensions, delete, undo / redo, `build_feature`.
    - `sketch/tool_state.py` — `SketchToolState`: Select / Draw / Modify / Dimension state machine, inference-driven
      snap resolution, typed-value HUD state, polyline arc toggle, `select_target` (points before curves).
  - **Pro sketching (Phase 3A.5, GUI-free):**
    - `sketch/equations.py` — compiled constraint equations with exact analytic Jacobians (row owners name the
      constraints in a conflict); regular tangency forms for shared endpoints.
    - `sketch/solver.py` — min-norm Newton fast path, SciPy `least_squares` fallback, conflict diagnosis and the
      minimal conflict core (drop-one-and-recheck, only on rollback, capped at 50 ms → falls back to the full set).
    - `sketch/drag.py` — `DragSolver`: weighted min-norm Newton per frame on the connected component only.
    - `sketch/inference.py` — `SnapIndex` (cached per sketch revision) + `infer()`: endpoint / midpoint / center /
      quadrant / intersection / on-curve snaps, H/V guides, tangent / perpendicular / parallel hints, glyph text.
    - `sketch/hud.py` — HUD fields per tool step, `HudState`, `apply_typed` (typed values → point + dimensions).
    - `sketch/modify.py` — trim, extend, fillet, chamfer (virtual sharp corner), offset, mirror, linear / circular
      pattern, construction toggle, chain detection.
    - `sketch/annotations.py` — constraint glyph layout + hit test, dimension labels + hit test, window selection
      (inside / crossing).
    - `sketch/commands.py` (fix round) — the **command registry** (name, group Draw / Modify / Constrain /
      Dimension / Sketch, shortcut, one-line how-to, icon key) that feeds buttons, tooltips, the prompt line and the
      right-click menu; `match_constraint` (which references complete a constraint), `ConstraintPick` (tool first,
      then pick, with prompt text), `valid_constraints` / `valid_dimensions` for a selection, hover descriptions.
  - `tessellation.py` (B-Rep → mesh), `sample_parts.py` (built-in mounting bracket).
- **`print_export/`** — `validation.py` (watertight / manifold / volume checks), `exporters.py` (`.3mf`, `.stl`, `.step`).
  `print_checks.py`: what is hard to print (numbers in, `Problem`s with their places out, `problem_text` for the words). Shown by
  `ui_desktop/print_check_panel.py`; the marks are `set_print_marks` / `set_lit_marks` in `viewport.py`; `check_for_printing` in `main_window.py` ties them together
  and `_forget_print_check` drops an old result.
- **`sketch_ingest/`** — Phase 2 paper-sketch pipeline: `contracts.py` (dataclasses), `preprocess.py`, `vectorizer.py`,
  `label_ocr.py` (label blobs, crop variants, glyph-shape digit check, batched Tesseract), `ocr_dimensions.py`
  (parsing, read consolidation, placement binding `bind_labels`, `sanity_check_callouts`), `pipeline.py`
  (`SketchIngestPipeline`, `SketchToCadBinder`), `editing.py` (review-dialog editing helpers, `EditHistory`).
  - **Base Drawing Studio (GUI-free):** `local_ai/` (engine + model download, hardware check, `llama-server` on
    `127.0.0.1`, the on / off setting), `vlm_harness.py` (photo preparation and crop, view splitting, answers → blueprint,
    non-AI fallback), `bar_reader.py` (long parts with notches: `find_bars`, `solve_chain`), `corner_reader.py` (desk tops with mitered boards:
    `find_corner_top`, `read_corner_top`), `sketch_reader.py` (the two questions per view and the checks against the ink: `find_outlines`,
    `find_loops`, `match_holes`, `parse_labels`, `choose_overall_size`), `blueprint.py` (`DrawingBlueprint`, view
    reconciliation, geometry checks, `recheck_blueprint_after_edit`), `design_variants.py` (V1 to V4), `studio_render.py` (SVG),
    `image_files.py` (photos from any folder), `size_text.py` (typed and written sizes), `solid_parts.py`, `solid_reader.py`, `solid_builder.py` (parts that are not flat).
- **`ui_desktop/`** — Qt 6 GUI:
  - `app.py` (entry point), `main_window.py` (`CadMainWindow`: menus / toolbars, sketch-mode state machine
    `idle` / `pick_face` / `editing`, document undo / redo), `viewport.py` (VTK viewport, picking, sketch input hooks,
    overlay renderer layer), `feature_tree.py`, `inspector.py`.
  - The look (branch `ui-polish`): `theme.py` (colors and the one style sheet, `main_button`), `icons.py` (line drawings of the icons), `window_layout.py` (the two layouts: `_line_up`,
    `arrange_tools`; `_open_panel` / `_show_inspector` open panels only when needed; `FloatingPanel` holds the sizes of the open tool; panels scroll and remember their size; only `app.main()` saves the layout, so tests never do), `camera.py` (orbit, zoom to the mouse, glides) and
    `view_cube.py`. The groups of tools are `part_tools` and `sketch_ribbon` (both `SketchRibbon`), filled in `main_window._build_part_tools`; a new tool
    goes there too (`tests/test_ui_layout.py` says so). `tests/test_ui_fits.py` opens every panel in four window sizes and fails when a text or button is cut off.
  - Moving the view: `mouse.py` (the presets: which button turns, shifts), `settings_dialog.py` (Edit > Settings), `camera.py` (`keep_in_sight`: a piece of the part always stays in view).
  - Clicking: `cad_core/sketch/model_picking.py` `things_under()` gives everything under the mouse, the likeliest first; `pick_rules.py` / `pick_mode.py` say what the open
    tool can use, name it at the mouse and step through what overlaps. `cad_core/modeling/shape_facts.py` tells holes, rods and flat faces apart and finds their rims;
    `cad_core/sketch/areas.py` the closed areas of a sketch. `tests/test_real_mouse.py` moves and clicks a real mouse in a virtual screen (Xvfb, xdotool) at 1.0x and 1.45x;
    it is skipped where these are missing.
  - Tips: `commands.py` is the one table of all commands (name, sentence, search words, shortcut, picture) with the search and the `Keymap`. **A new tool needs a row there
    and an action in `_init_tips(first, also)` at the end of `_build_menus_and_toolbar`** (an assertion says so). `tip_pictures.py` draws the moving pictures, `tips.py` has the cards, the
    search box, the keys for the bottom bar (`keys_now`) and Help > Keyboard Shortcuts.
  - `sketch_mode.py` — `SketchOverlay` (VTK actors for grid / geometry / preview / guides / window / conflict
    highlight / glyphs / labels), `SketchPanel` (DOF readout, dimension table, Finish / Cancel), `HudWidget`
    (typed-value fields at the cursor), `InlineValueEditor` (in-canvas dimension entry).
  - `sketch_ui.py` (fix round) — code-drawn icons, `FlowLayout`, `SketchRibbon` (the grouped tool panel),
    `CommandLine` (prompt line), `HoverTip`, `QuickTipsPanel`.
  - `sketch_import_dialog.py` — Phase 2 import & review dialog (+ import mode choice, Edit in Sketch Mode).
  - `tool_mode.py` + `tool_panel.py` (stage 2) — window state `"tool"` and its one panel for all stage 2 tools; the Extrude ... Chamfer
    panel below is separate;
  - `solid_panel.py` (3B) — `SolidFeaturePanel`, the Extrude / Revolve property dock (tabbed with the Inspector);
    `main_window.py` adds the Solid menu / toolbar, `sketch_state == "feature"`, the up-to-face pick and the depth
    arrow wiring; `viewport.py` the tinted preview and the draggable arrow. Run 2: the Hole and Fillet / Chamfer
    pages of the same panel; `viewport.py` edge picking / hover / picked-edge highlight on the session's pick model
    (`pick_entity`, `set_picked_edges`, `hover_edge_filter`).
  - `drawing_studio_dialog.py` (Base Drawing Studio, `Ctrl+Shift+I`), `solid_form.py` (shape and sizes of a solid part), `local_ai_settings_dialog.py` (AI toggle, warning,
    downloads), `length_box.py` (a size that is asked for), `worker_utils.py` (closing a window without killing its running thread).
- **`tests/`** — `test_units`, `test_sketch_solver`, `test_modeling`, `test_print_export`, `test_sketch_ingest`,
  `test_sketch_editing`, `test_ui_smoke`, `test_sketch_mode_core` (GUI-free 3A), `test_ui_sketch_mode` (offscreen 3A),
  `test_sketch_solver_core`, `test_sketch_inference_hud`, `test_sketch_modify_tools` (GUI-free 3A.5),
  `test_ui_sketch_pro` (offscreen 3A.5), `test_handtest_fixes` (fix round A–B), `test_sketch_commands` (GUI-free C),
  `test_ui_discoverability` (offscreen C), `test_import_drive_mode` (D); 3B: `test_solid_ops` (S1),
  `test_face_refs` + `test_rebuild_3b` (S2), `test_feature_edit` + `test_ui_solids` (S3), `test_solids_integration`
  (cross-slice, pre-3B files, STL); run 2: `test_hole_ops` (S1), `test_edge_refs` (S2), `test_feature_edit_run2`
  (S3), `test_ui_run2` (S4), `test_run2_integration` (cross-slice); studio: `test_local_ai`, `test_drawing_blueprint`, `test_design_variants`,
  `test_sketch_reader`, `test_bar_reader`, `test_corner_reader`, `test_ui_drawing_studio`; `conftest.py` (QSettings isolation); photos and the pre-3B project files
  (`pre3b_*.cadproj.json` + `pre3b_expected.json`, saved by `1883db6`) in `tests/fixtures/`.

## 4. What Is Working
### Phase 1 — Core CAD Engine, Desktop Viewer & Print Export
- Parametric `PartDocument` (`SketchFeature`, `ExtrudeFeature`, `RevolveFeature`, `FilletFeature`, `ChamferFeature`, `BooleanFeature`) with JSON save/load.
- Bounded 2D constraint solver (`max_nfev` caps, active-variable pruning, clean divergence fallback).
- OpenCascade B-Rep rebuilds, adaptive tessellation, watertight manifold mesh validation, and `.3mf` / `.stl` / `.step` export.
- `CadMainWindow` (PySide6 + VTK viewport, feature tree, property inspector, `mm` ↔ `in` unit toggle).

### Phase 2 — Deterministic Paper Sketch Ingestion & Interactive Review (`sketch_ingest/` & `ui_desktop/sketch_import_dialog.py`)
- **Preprocessing (`preprocess.py`):** Page-quad perspective deskew, BGR illumination normalization, blue/colored & thin horizontal ruled-line suppression, pen-lift gap outer-cavity bridging, external open dimension-bar filtering, and multi-stroke broken hole coalescing.
  - Outer-outline bridging: isotropic disc closing first; if no outline closes, escalates to **horizontal + vertical line closings** (`_directional_bridge_close`, same `k_bridge` gap budget) that join thin tapered stroke tips meeting end-to-end along a straight edge. Diagonal elements are deliberately not used (they chamfer inside corners onto corner holes).
  - Outline acceptance: `MIN_OUTER_CAVITY_FRAC = 0.01` of the image **and** both bounding-box sides ≥ the frame-stroke span (rejects holes/glyphs). Hole noise floor is `min(0.025% of image, 0.4% of the outline)` so a small drawing on a big photo keeps its holes. Works down to ~2.3% outline coverage on IMG_5992.
- **Vectorization (`vectorizer.py`):** Circular jitter smoothing before split detection, collinear & post-snap corner-bevel merging, default `8°` orthogonal H/V/90° snapping, leader-tick pruning, circularity + `cv2.fitEllipse` + Kasa/Taubin circle fits + `cv2.HoughCircles` fallback.
  - `IMG_5991.jpg` / `tests/fixtures/sample_hand_sketch.jpg` → `4` lines + `4` circles.
  - `IMG_5992.jpg` / `tests/fixtures/IMG_5992.jpg` → `4` lines (closed axis-aligned rectangle) + `4` corner circles.
- **Scale & Dimension Binding (`pipeline.py`, `ocr_dimensions.py`):** Local Tesseract OCR with hand-print normalizations (`I0`/`l0`→`10`, `2O`→`20`, `DIA`/`MM`) flagged `needs_review=True` when uncertain; `SketchToCadBinder` performs proportional X/Y pre-scaling, `(0,0)` origin normalization, interior hole wall-clearance clamping, and assigns editable semantic parameter names (`width`, `height`, `hole_1_dia`..).
  - **Import modes (fix round):** **Dimensions drive geometry** (dialog default; `mode="drive"`) keeps the drawing's
    proportions, adds H / V + joined corners, makes every assigned dimension a named constraint and lets the solver
    reach the exact size (80 × 50 is exact whatever the drawing's proportions); holes keep their relative position
    inside the solved outline, clear of the walls; result at (0, 0). **Proportional scaling** (`mode="proportional"`,
    still the API default of `ingest_to_part_document` / `SketchToCadBinder.bind`) is the older behaviour below.
    **Edit in Sketch Mode** builds the part and opens `sk_imported` in the main sketcher.
  - **Scaling note (proportional mode):** hand-drawn proportions are rarely exact (IMG_5992 is drawn at aspect ~1.73, not 80/50 = 1.6). Assigning only the 80 mm width scales uniformly (→ ~80 × 46). **Assign both 80 and 50** (and the hole diameters) for an exact 80 × 50 plate with 10 mm holes; the binder scales X and Y independently.
- **Editing helpers (`editing.py`, GUI-free, unit tested in `tests/test_sketch_editing.py`):** `PxMmMapper` (image px ↔ sketch mm, Y-up), draw-tool shape builders, endpoint + Shift H/V snapping (shared with sketch mode via `cad_core/sketch/draw_tools.py`), rubber-band preview polylines, `delete_primitives`, `plan_conversion_groups` / `convert_selection_grouped` (per-hole conversion, all-or-nothing), and the deep-copy snapshot `EditHistory`.
- **Sketch Import & Review Dialog (`sketch_import_dialog.py`):**
  - Runs OpenCV + Tesseract analysis and 3D B-Rep rebuilds off the UI thread (`QThread`).
  - Forgiving ~14 px picking, hover/selected glow halos, `Ctrl/Shift+Click` toggle, **Select All Holes**, left-drag rubber-band box selection (`Shift+Drag` additive), batch dimension assignment, and the **Shapes (Convert Selection)** toolbar (`Line`, `Circle`, `Arc`, `Rectangle`, `Slot`, `Spline`).
  - **Select All Holes → Circle** converts each separate hole into its own circle; dimension rows follow each hole. Overlapping fragments of one hole still merge.
  - **Draw toolbar:** `Select`, `Draw Line`, `Rectangle`, `Circle` (center + rim), `Arc` (start, end, pass-through), `Slot` (2 cap centers + side point). Dashed live preview; `Shift` = exact H/V; clicks snap to existing endpoints within 14 px (snap wins over Shift); `Esc` cancels the shape, a second `Esc` returns to Select. Drawn shapes are normal primitives: selectable, dimensionable, and cut in the 3D rebuild.
  - **Undo / Redo** (`Ctrl+Z`, `Ctrl+Y` / `Ctrl+Shift+Z`, 100 steps) covering drawing, conversions, deletions and all dimension-table edits; **Delete Selected** (button + `Delete` key).

### Phase 3A — Interactive 2D Sketching inside `CadMainWindow`
- **Start a sketch:** `Sketch` menu / toolbar → **New Sketch on XY / XZ / YZ**, or double-click an origin plane in the feature tree. **Sketch on Face** waits for a face pick in the viewport; a non-planar face shows *"face #N is not planar"* in the status bar and keeps waiting; `Esc` cancels. The camera switches to a parallel projection looking down the plane normal (plane +Y up) and is restored on exit; the plane gets its own grid (10 mm / ½ in), the world grid is hidden and the model is drawn translucent. Sketch geometry is drawn in an overlay renderer layer (same camera, cleared depth) so the solid never hides it.
- **Tools** (`Sketch Tools` toolbar, visible only while sketching): Select, Line, Rectangle, Circle, 3-Pt Arc, Slot, Dimension, Grid Snap toggle, Undo, Redo, Delete, Finish / Cancel. Same UX as the import dialog: live preview, 14 px pick tolerance (converted to mm at the current zoom), snap priority *existing sketch point (incl. a fixed origin point) > Shift H/V > grid* (1 mm, or 1/16 in in inch mode; circle radius / slot half width snap to whole steps). `Esc` clears the shape in progress, then returns to Select (never leaves the sketch).
- **Constraints:** a point snap adds a `CoincidentConstraint`; Shift (or an exactly axis-aligned result) adds Horizontal / Vertical to a line; rectangles get 2 H + 2 V with shared corners.
  - **Slots** get 2 construction cap diameters + point-on-line + 3 perpendiculars (5 DOF, tangent by construction). The solver's distance-based line/arc tangency is singular at the tangent point (a double root), so a free slot built with it reported 9 DOF instead of 5. The construction diameters also give you lines to dimension the slot width on.
  - **Dimension** tool: line → length, circle → diameter, arc → radius, point + point → distance; it asks for the value (display units) and names it `d1`, `d2`, … Values are also editable in the sketch panel table.
- **Solve on every edit, with rollback:** each edit runs the bounded solver; a CONFLICTING result (diverged / contradictory) restores the exact pre-edit sketch and reports *"… rolled back …"* in the panel (red) and status bar. A manual dimension that adds redundant equations is rejected the same way; redundant *automatic* H/V constraints are silently dropped instead.
- **Colors / DOF:** `Sketch.analyze_dof()` (null space of the full Jacobian) marks each point / radius free or fixed: fully constrained geometry is green, under-constrained light blue, construction grey. The sketch panel shows **"DOF remaining: N"**.
- **Finish / Cancel:** the session edits a copy; Finish creates `sk_N` / "Sketch N" (or replaces the edited sketch in place, same id and position, so dependent extrudes keep working), rebuilds, and records **one** document undo step. An unchanged re-edit or an empty new sketch adds nothing. Cancel asks before discarding changes. Double-click a sketch in the tree to re-enter it. Finished sketches not yet used by an Extrude / Revolve are drawn as thin reference wires.
- **Undo / Redo:** `Ctrl+Z`, `Ctrl+Y` / `Ctrl+Shift+Z` go to the sketch history while sketching and to the **document history** otherwise (Finish Sketch, Delete / Suppress feature, inspector Apply, edge Fillet / Chamfer; 100 steps; reset on New / Open / Load; display units are not part of it). Document-changing actions (New / Open / Import / Export / samples / Rebuild / tree / units) are disabled while sketching, and entering / leaving sketch mode never touches the document history.
- **Tests:** `tests/test_sketch_mode_core.py` (plane ↔ world for datum planes and arbitrary / oblique / reversed faces, ray-plane picking, constraint generation, DOF, solver rollback, redundancy, session undo, tool state) and `tests/test_ui_sketch_mode.py` (offscreen: new sketch on XY → rectangle + circle → dimension → finish → JSON round trip → extrude volume; document undo across mode switches; Sketch on Face incl. non-planar rejection; rollback / Esc / delete).

### Phase 3A.5 — Pro sketching UX
- **Solver core:** exact Jacobians (no finite differences), min-norm Newton with SciPy fallback, regular tangency at
  shared endpoints (fillet / tangent arc DOF counts are right). New constraints: midpoint, symmetric, point H/V
  alignment, angle to X, point-to-line distance, chain offset, fix; ellipse entity. All save / load.
- **Conflicts:** a rolled-back edit names the constraints involved (*"Conflicting: Length d1, Equal …"*), drawn in red
  (geometry, glyphs, dimension labels) until the next good edit. The minimal core runs only on rollback, never per
  drag frame, and gives up after ~50 ms (reports the full set).
- **Inference snaps:** endpoint, midpoint, center, quadrant, intersection, on-curve; dotted H/V guides from nearby
  points (cursor positioning only, no constraint); tangent / perpendicular / parallel hints; the glyph of the
  constraint that will be added is shown at the cursor. Hold **Ctrl** to suppress snapping.
- **Typed values (HUD):** while drawing, type a value (fields per tool: line L / A, circle D, rectangle W / H,
  fillet R, offset D …); Tab / Shift+Tab switch fields, Backspace edits, Enter places the point. Typed values become
  named dimensions in the same undo step.
- **Drag-solve (Select tool):** drag a point / line / circle rim; constraints hold, fully constrained geometry stays
  put; one undo step per drag, Esc puts it back. Mouse moves are coalesced (one solve per event-loop pass).
- **Tools:** polyline (A toggles tangent arc, Enter / Esc ends), center rectangle, polygon, ellipse, spline (click
  the first point to close); fillet, chamfer, trim, extend, offset, mirror; linear / circular pattern (plain copies
  with Equal constraints); construction toggle (X).
- **Constraints:** Sketch → Constraints menu and the *Sketch Constraints* toolbar (tangent, equal, parallel,
  perpendicular, symmetric, concentric, midpoint, fix, coincident, horizontal, vertical, …) applied to the selection
  in click order (Symmetric: two points, then the axis). Redundant manual constraints are rejected. Glyphs (H, V, //,
  ⊥, tan, =, ◎, mid, on, fix, sym) sit beside the geometry; click one to select its constraint, Delete removes it.
- **Dimensions:** angle (two lines) and point-to-line distance added. The Dimension tool and a double-click on a
  label open an **inline editor** in the canvas (Enter applies, Esc cancels); the panel table still works.
- **Selection:** click (points before curves), Ctrl+click toggles, window drag left → right = inside, right → left =
  crossing (dashed), Ctrl keeps the old selection; Delete removes entities and selected constraints.
- **Shortcuts** (only while sketching): L line, R rect, C circle, A arc, P polyline, T trim, O offset, D dimension,
  X construction, Esc cancel / exit tool. **Help → Keyboard Shortcuts** shows the cheat sheet. VTK's own key
  bindings (e.g. `3` stereo, `e` exit) are switched off while sketching so typed digits reach the HUD.
- **Test note:** `test_sketch_mode_core`'s unknown-tool example changed from `"spline"` (now a real tool) to
  `"bezier_lasso"`; the assertion is unchanged.

### 3A.5 hand-test fix round (owner feedback, items 1–12)
- **Bugs (A):** (1) New / Open / Load Sample clear the viewport (no stale VTK mesh). (2) Leaving sketch mode clears
  every sketch overlay; the "yellow sketch left in 3D" was the *finished sketch's reference wire*, now drawn muted
  blue-grey and hideable from the tree. (3) Polygon N: typed live (3–64), Tab D↔N, `+` / `-` / wheel; every HUD
  tool's second field is tested. (4) Sketch view locked normal to the plane (no orbit; right / middle drag pans,
  wheel zooms); **Look At** (`N`, button, menu). (5) Sketch keys are window-wide (app event filter, ignored while a
  text field has focus); the viewport gets focus on sketch entry. (6) Import dialog: a typed Value cell drives
  Assign / Update and the spin box (Enter commits). (7) `-m ui_desktop.app` fixed (lazy package import + main guard).
- **Layout (B):** (8) The app starts with an empty "New Part"; samples stay in the File menu. (9) View menu: every
  dock (Feature History, Inspector, Sketch) as a toggle + **Reset Layout**. (10) View → **Show Bodies While
  Sketching** (default on, dimmed); bodies in the tree have a check box / Hide-Show menu; finished sketches too.
  Visibility is view state (not saved, not undoable).
- **Discoverability (C, item 11):** the sketch tool panel is a full-width top dock while sketching: labeled groups
  Draw / Modify / Constrain / Dimension / Sketch, icon + text buttons (icons painted in code), rarely used tools in
  **More** / **Pattern** dropdowns, wraps to more rows instead of hiding tools (2 rows at 1380 px). Rich tooltips
  (name, shortcut, how-to). **Command line** under the viewport always shows the current step, with a
  **Shortcuts (F1)** link. Constraint buttons work **both ways** (fitting selection → applied at once; otherwise pick
  mode: wrong picks are refused with a hint, a complete set applies itself, Enter applies, Esc ends). **Right-click**
  (no drag) selects what is under the cursor and lists only the constraints / dimensions that fit, plus
  Construction / Delete / Look At / Finish / Cancel. **Hover** names geometry ("Line 3 — free to move") and highlights
  constraint glyphs ("Parallel: Line 2 ∥ Line 5"). **Quick tips** on the first sketch (Don't show again → QSettings;
  Help → Quick Tips). The old *Sketch Tools* / *Sketch Constraints* toolbars are gone (`sketch_toolbar` /
  `constraint_toolbar` now name the panel and its Constrain group).
- **Data-driven import (D, item 12):** see Phase 2 "Import modes". Tested on IMG_5991 (80 × 50, 4 × Ø10 inside;
  also 50 × 80, 200 × 30, 30 × 120) and in the dialog + window.
- **Test changes:** the start document is now empty, so `test_ui_smoke` and two `test_ui_sketch_mode` tests load the
  mounting bracket explicitly; their assertions are unchanged.

### Hardening pass before Phase 3B (hand-tested 2026-12-06 and pushed)
Goal: the sketcher never ends up broken or red from normal clicking. Commits `445f3ca` .. HEAD.
- **Dimension tool pairs (hand-test bug):** circle then line went red (it dimensioned the line on its own).
  Now, while the first pick's value is still open, a second curve turns the pick into a distance with circles /
  arcs counting from their **center**: circle / arc + line (either order) = center-to-line, circle / arc +
  circle / arc = center-to-center, point + circle / arc = point-to-center (`SketchToolState.dim_followup`,
  ended by `end_dimension_pick()` when the value is committed / cancelled). A conflicting or redundant **new
  dimension is refused cleanly**: sketch unchanged, nothing red, the reason in the status bar.
- **Click matrix** (`tests/test_sketch_click_matrix.py`): every tool x pick combination (point, line, circle,
  arc, glyph, empty), GUI-free and in an offscreen window; valid result or clean refusal, exact undo / redo.
  Found: Redo kept a refused edit's red highlight (fixed).
- **Random actions** (`tests/test_sketch_random_actions.py`): 10 seeds x 50 tool / click / undo / redo /
  constraint / modify steps on 6 seeded sketches, reproducible. Found and fixed (guards in
  `SketchEditSession._apply_edit`): an edit that shrinks an existing curve to zero size (Vertical on a horizontal
  line), an unconverged solve (residual between 1e-6 and 1e-4 mm; the gate is relative to the sketch's residual
  before the edit, so older / imported sketches stay editable), runaway coordinates (offset of a chain folding
  back, ~1e16 mm), Trim on a zero-length line (ZeroDivisionError), a stale Dimension pick after Delete.
- **Crash guard** (`ui_desktop/crash_guard.py`, installed in `app.main()` only): unhandled exceptions (Qt slots,
  threads, QThread workers) -> `logs/cad3dprint.log` (rotating; `CAD3DPRINT_LOG_DIR` overrides) + a friendly
  dialog with the traceback under Details (no re-entry, repeats rate-limited). Import worker / Open / Save /
  Export errors now keep their traceback in the log.
- **Code review (`/code-review high 583c6c4..HEAD`) fixes:** Fix on a circle also locks its radius; a red
  "Check value" read stays flagged through the import dialog's Generate; a borrowed OCR unit converts the value
  (25.4 + `1"` no longer gives 25.4 in); constraints that do not fit their references roll back instead of
  raising from the solver; "angle to X" may be 0 / negative; conflict-core widening keeps implicit arc /
  ellipse equations; drive-mode origin includes arc bulges; Tesseract batch has one deadline and never orphans
  a process. The `Sketch` / `CAD Toolbar` toolbars got object names (Qt `saveState()` warning).

### Phase 3B run 1 — Extrude, Revolve, face-linked sketches (team mode; hand-tested, approved 2026-12-07, pushed)
Built as three parallel slices on a shared interface skeleton (`ec55b5b`), each peer-reviewed, plus a combined-diff
review (a second Claude reviewer: the `gemini` CLI now reports "This client is no longer supported"), then merged.
- **Extrude** (Solid → Extrude... or **E**, on the sketch selected in Feature History, else the latest sketch no
  feature uses yet): extent **Blind / Through All / Up to Face**, direction **Normal / Reverse / Symmetric**,
  operation **Add / Cut / New body**, **draft** (+ narrows away from the sketch plane, holes widen; symmetric =
  widest at the sketch plane). Through All ends exactly at the body's extent (an added one is flush). Up to Face
  goes to the picked face's *plane* (also past its edges; inclined → wedge); its side is automatic (Direction is
  disabled). A new Cut on a face sketch defaults to Reverse (into the body). Through All + New body is refused.
- **Revolve** (Solid → Revolve...): axis = sketch X / Y axis or any sketch line (construction lines first; the axis
  follows the line at every rebuild and runs from the line's start to its end), angle (0, 360], Normal / Reverse /
  Symmetric. A profile that crosses the axis is refused with a plain message.
- **Feature panel** ("Feature" tab next to the Inspector): typed values (the distance has focus), live preview after
  120 ms (tinted: green add, orange cut, purple new body), a draggable **depth arrow** for blind extrudes (4 px drag
  threshold; dragging through the sketch plane flips Normal / Reverse; 0.1 mm / 0.01 in snap), red errors / amber
  warnings including downstream features that would fail or lose their face. **Enter = OK** (only from the panel or
  the view), **Esc = Cancel** (first Esc stops a face pick). OK = one undo step; OK without a change = none;
  Cancel = nothing. While the panel is open the tree, Inspector and document actions are locked.
- **Edit**: double-click an Extrude / Revolve in Feature History (or right-click → Edit Feature...). Suppressed
  features preview as active and stay suppressed. Downstream features rebuild.
- **Sketch on Face follows its face** (fixes §5 item 8): Sketch on Face stores a `FaceRef` (producer feature +
  role). Extrude caps, extrude side faces from sketch lines (straight walls), Through All start caps and the end
  faces of a partial revolve are linked; the rebuild moves the sketch rigidly with its face (translation for caps,
  rotation for revolve ends / turning side lines). If the face can't be followed (producer deleted, suppressed,
  failed, later in the tree, or the face is gone) the sketch keeps its last plane and gets an amber **Warning**
  badge ("Not following its face: …"). The Inspector says "On face: linked to … / not linked (fixed plane)".
- **Errors**: `FeatureError` messages show as is ("The cut removes the whole body 'Main' - nothing would be left",
  "Through All: the body is not on this side of the sketch (try the other direction)", "draft angle too large for
  this depth …"); other kernel exceptions are logged and summarised ("OpenCascade could not build this extrude
  (…)"). A rebuild never raises.
- **Compatibility**: pre-3B `.cadproj.json` files load and rebuild to the identical shape (fixtures saved by
  `1883db6`); new JSON keys are optional.
- **Test changes at the merge** (both slice tests had been written against the step-0 stubs; their assertions are
  kept and the merged behaviour is asserted too): `test_rebuild_3b::test_parameter_value_error_passes_through_as_a_user_message`
  now drives the plain-`ValueError` path with a monkeypatch (a negative distance is caught by S1 as a
  `FeatureError` now, also asserted); `test_ui_solids::test_inch_minimum_up_to_face_rules_and_stale_face_cleared`
  edits a second extrude and picks the first one's top face (a feature may not extrude up to its own face, which
  only became visible once faces were linked; the refusal is asserted). S3 also changed one assertion in its own
  new test during its fix round (a reversed sketch axis is no longer "the same axis").
- **Review fixes worth knowing**: OpenCascade 7.9.3 *crashes the process* when `BRepOffsetAPI_MakeOffset` offsets a
  single full circle of r ≤ 1 inward (a drafted M2 hole / 2 mm pin) — full circles are now offset analytically, with
  a subprocess regression test. Booleans with `SameParameter` mutated the caller's sketch faces in the drafted path —
  each drafted half works on a copy.

### Phase 3B run 2 — Hole wizard, fillet / chamfer on picked edges (team mode; merged into `holes-and-edges`, awaiting hand test)
Four parallel slices on a step-0 skeleton (`823156b`), each peer-reviewed and fixed, plus a combined-diff review run
twice (before and after the fix rounds; a second Claude reviewer stood in: the `gemini` CLI now says "This client is
no longer supported for Gemini Code Assist for individuals" and points to Google's Antigravity).
- **Hole** (Solid → Hole... or **H**): type **Simple / Counterbore / Countersink**, **Size** M2 / M2.5 / M3 / M4 / M5
  / M6 / M8 and **Fit** clearance close / normal / loose, tap drill, heat-set insert fill in the diameter and seat
  (typing a value makes it "custom"); extent Blind (depth, optional drill point) / Through All; direction (a hole on a
  face goes into the body by default). **Positions:** the selected sketch's circle centres and points (else the
  latest unused sketch with some), or **click placement**: Pick Face, then click on the face to add positions
  (Remove Last / Clear); they are saved as a face-linked sketch, so the holes follow the face. Holes that miss the
  body are skipped with an amber warning.
- **Fillet** (Solid → Fillet... or **F**) / **Chamfer** (Solid → Chamfer..., equal distance only): click edges to add
  / remove them, click a face to add all its edges; the list names each edge in words ("Extrude 1 side / Extrude 1
  end_cap"); live preview. Seam edges (the hidden join line of a cylinder) can't be picked. Inspector "Add Fillet /
  Chamfer on Edge" opens the same panel with that edge.
- **Picked edges follow the model:** an edge is saved as the two faces it joins (`EdgeRef`) and found again after
  upstream changes (distance, direction, hole size / type). If it can't be found unambiguously it is **skipped with
  a warning** (or the feature fails when none is left) — never moved to a different edge. Older index-based fillets
  still load and build as before.
- Same panel rules as run 1: Enter = OK, Esc = Cancel, OK = one undo step, OK without a change = none; the toolbar
  Pick box is locked while the panel is open. Double-click a Hole / Fillet / Chamfer in Feature History to edit it.
- **Lead fixes at the merge:** a refused fillet / chamfer names the edges in words ("Could not round any of the 2
  edges at radius 45 mm: Extrude 1 side (Line 6) / side (Line 7); … (try a smaller radius)");
  `references._profile_center` gave only the last loop's centroid for a multi-loop sketch (now area-weighted, with
  a regression test).

### Hand-test checklist — Phase 3B run 2 (for the owner)
Start: `.\.venv\Scripts\python.exe -m ui_desktop.app`. Units mm (toolbar "Units").
**A. Plate**
1. Sketch → New Sketch on XY Plane. Press `R`, click near (0, 0), then near (60, 40). Click **Finish Sketch**.
2. Press `E`, type `8`, press **Enter**. Expect a 60 x 40 x 8 plate.
**B. Hole by click placement**
3. Click on empty background (nothing selected), press `H`. The Feature tab opens on "Hole 1 (new)".
4. The panel is already waiting for a face ("Picking... (Esc stops)"): click the plate's top face. This first click only
   chooses the face ("0 positions - click to add"). Then click it 3 times at different spots: 3 positions, and an
   orange (cut) preview hole at each click.
5. **Remove Last**: back to 2 positions.
6. Type: **Counterbore**; Size **M3**; Fit **clearance (normal)**. Expect diameter 3.400, counterbore 6.500 x 3.300.
7. Extent **Through All**. Press **Enter**. Expect "Hole 1" (and a new sketch) in Feature History, holes through
   the plate with counterbores at the top; status bar "Cut 2 hole(s), diameter 3.400 mm".
8. Ctrl+Z once: both the hole and its sketch go. Ctrl+Y: back.
**C. Presets and custom values**
9. Double-click "Hole 1". Change Size to **M5**: diameter 5.500, counterbore 9.500 x 5.400. Change Fit to
   **heat-set insert**: diameter 6.400 and depth 10.500 (the depth is used when Extent is Blind;
   set Extent **Blind** to see it). Press **Esc**: nothing changes (still M3 through).
10. Double-click "Hole 1", type diameter `4`, press **Enter**. The Inspector's Preset row says "custom (was M3
    clearance (normal))".
11. Double-click "Hole 1", Type **Simple**, then back to **Counterbore**: the counterbore values return. Press
    **Enter**; Ctrl+Z should undo only the diameter change from step 10 (no extra step).
**D. Fillet and chamfer**
12. Press `F`. Hover a top edge of the plate (it highlights), click it, click another one. Expect 2 entries in the
    Edges list and a live rounded preview. Type radius `3`, press **Enter**.
13. Change Display to **Shaded** (no edges drawn), press `F` again: edges still highlight under the mouse and are
    pickable. Hover a hole's wall: its vertical seam line does NOT highlight. Press **Esc**.
    Then Solid → **Chamfer...**, click the top rim of one counterbore, distance `0.5`, **Enter**.
14. Click a face (not an edge) in a fillet panel (press `F`): all its edges are added. **Clear**, then **Esc**.
**E. Edges follow the model**
15. Double-click "Extrude 1", change the distance to `12`, **Enter**. Fillet and chamfer stay on the same edges at the
    new top; no amber warning. Then back to `8`.
16. Double-click "Hole 1", Size **M4**, **Enter**. The chamfer moves to the bigger rim (no warning).
17. Double-click "Extrude 1", Direction **Reverse**, **Enter**. The plate goes below the grid; holes, fillet and
    chamfer follow (known: click-placed holes mirror across the face sketch's X axis, as run-1 face sketches do).
    Expect no edge rounded that you did not pick; a skipped edge would show an amber warning. Ctrl+Z.
18. Make the fillet fail on purpose: double-click "Fillet 1", radius `45`. Expect a red message naming the edges in
    words and "try a smaller radius". **Esc**.
**F. Save / load / export**
19. File → Save As… `run2.cadproj.json`, File → New, File → Open it: same part, Feature History OK, no warnings.
20. **Validate Mesh**: watertight, manifold. **Export .STL** and open it in your slicer: holes, counterbores,
    fillet and chamfer present.
21. Open an older project (run 1 era): loads and builds as before.

### Hand-test checklist — Phase 3B run 1 (for the owner)
Start: `.\.venv\Scripts\python.exe -m ui_desktop.app`. "Status bar" = the line at the very bottom (size, volume).
**A. Extrude**
1. Sketch → New Sketch on XY Plane. Press `R`, click near (0, 0), then near (40, 30). Click **Finish Sketch**.
2. Press `E` (or Solid → Extrude...). The **Feature** tab opens on the right with the Distance selected. Type `5`:
   after a moment the plate preview appears (green) with a yellow arrow. Press **Enter**. Feature History shows
   `[Extrude] Extrude 1  OK`.
3. Ctrl+Z: the plate disappears. Ctrl+Y: it is back.
4. Double-click `Extrude 1` in Feature History. Grab the **yellow arrow tip** with the left mouse and drag up: the
   Distance follows. Release, then just click the arrow without moving: the value does not change. Press **Esc**:
   the plate is unchanged; the Edit menu's Undo item still names "Add Extrude 1" (Cancel added no step).
5. Double-click `Extrude 1` again, set **Draft** `10`: the preview tapers. Set it back to `0`, click **OK** (no
   change → no new undo step).
**B. A sketch that follows its face**
6. Sketch → Sketch on Face..., click the **top** of the plate. Press `C`, click the middle, click ~5 mm out.
   Finish Sketch. Select `Sketch 2` in Feature History, open the **Inspector** tab: "On face: linked to Extrude 1 end
   cap".
7. With `Sketch 2` selected press `E`, Distance `4`, Draft `5`, Enter: a tapered boss on top.
8. Double-click `Extrude 1`, Distance `12`, Enter: the boss rides up with the top face (status bar height 16).
   Ctrl+Z: back to height 9.
9. Double-click `Extrude 1`, Direction **Reverse**, OK: the plate now goes down from z = 0 and the boss sits on its
   (now bottom) face, outside the plate, no warning. Ctrl+Z.
10. Right-click `Extrude 1` → Suppress Feature: `Sketch 2` shows an amber **Warning** badge; hover it: "Not following
    its face: … suppressed – using the last known plane". Right-click → Unsuppress Feature: the warning goes away.
**C. Through All and Up to Face**
11. Sketch on Face on the top again, draw a small circle (~Ø6) near a corner, Finish. Press `E`, Operation **Cut**:
    Direction switches to **Reverse** by itself. Extent **Through All**: orange preview of the hole. OK. Orbit
    (left-drag in empty space): the hole goes all the way through.
12. Double-click `Extrude 1`, Distance `20`, OK: the hole still goes all the way through.
13. Sketch → New Sketch on XY Plane, draw a circle **outside** the plate (e.g. centre near (60, 15)), Finish. Press `E`,
    Extent **Up to Face** (Direction greys out), click **Pick Face**, click the plate's top face: a post grows from
    z = 0 to the top of the plate. OK. Double-click `Extrude 1`, Distance `8`, OK: the post follows (height 8).
**D. Revolve**
14. Sketch → New Sketch on XZ Plane (away from the plate, at negative X). Press `L`, draw a vertical line from about
    (-40, 0) to (-40, 20), press Esc twice, click the line and press `X`: it turns grey (construction). Press `R`,
    draw a rectangle from about (-30, 0) to (-20, 10). Finish Sketch.
15. Solid → Revolve...: Axis shows the construction line first; pick it. Angle `360`: a full ring. Angle `90`,
    Direction **Symmetric**: a quarter ring centred on the sketch plane. OK.
16. Double-click the revolve, Angle `180`, OK: a half ring. Ctrl+Z / Ctrl+Y work.
17. Sketch on Face on one flat **end** of the half ring, draw a small circle, Finish, `E`, Distance `3`, OK. Double-
    click the revolve, Angle `120`, OK: the little boss turns with the end face.
**E. Units, files, export**
18. Toolbar **Units:** `in`. Double-click `Extrude 1`, click OK without touching anything: the Edit menu's Undo item
    still names the previous step (no rounding change). Units back to `mm`.
19. File → Save Project..., then File → New Empty Part, then File → Open Project... the saved file: the same model,
    all features OK.
20. File → Open Project... `tests\fixtures\pre3b_mounting_bracket.cadproj.json` (saved before 3B): it opens and
    looks like File → Load Sample: Mounting Bracket.
21. Toolbar **Validate Mesh**: "PRINT READY". File → Export STL (mm)...: open it in Bambu Studio.

**Hand-tested and approved by the owner on 2026-12-07.** Before that it was covered by offscreen tests, a real-window
smoke run and one real-window screenshot of the Extrude panel only.

### Hand-test checklist (fix round; for the owner)
Start: `.\.venv\Scripts\python.exe -m ui_desktop.app`.
1. The window opens on an empty part. File → Load Sample: Mounting Bracket shows it; File → New Empty Part → the 3D
   view is empty again.
2. Sketch → New Sketch on XY: the view looks straight down; Quick tips appear (tick "Don't show again", Got it).
   Right-drag: the view slides (no tilt). Press `N`: straight-on again.
3. Hover the tool buttons: each tooltip says what it does and its key. Make the window narrow: the panel goes to more
   rows, no `»`.
4. Click Rectangle (or press `R`), click two corners; read the Command line at each step. Press `Esc`.
5. Draw two slanted lines with Line. Click **Parallel** with nothing selected: the Command line says
   "Parallel: select 2 lines (0/2 selected)…"; click a circle (refused, with a hint), then both lines → applied.
   Esc ends it.
6. Select both lines (click, Ctrl+click) and right-click one: the menu shows Parallel / Perpendicular / Equal / Angle
   Dimension, not Tangent / Concentric.
7. Hover a line: a small label names it. Hover a constraint symbol (e.g. "//"): it turns yellow and is named.
8. Polygon: click the center, type `8` → 8 sides live; `+` / `-` or the wheel change it; Tab switches D / N.
9. Click Finish Sketch: no yellow left over; the finished sketch is a thin blue-grey outline. In Feature History,
   right-click the sketch → Hide Sketch / Show Sketch.
10. View menu: toggle Feature History / Inspector / Sketch off and on; Reset Layout brings them back. Toggle Show
    Bodies While Sketching while in a sketch on the bracket. In Feature History, open Bodies, right-click the body → Hide Body (or untick it).
11. Press F1 (or click "Shortcuts (F1)"): the shortcut list opens.
12. File → Import Paper Sketch → IMG_5991.jpg. Assign 80 to the bottom line, 50 to a side line, 10 to all holes
    (Select All Holes, type 10, Enter). Type a value straight in the table's Value cell + Enter: the box below
    follows. Keep "Dimensions drive geometry" and click **Edit in Sketch Mode**: the sketcher opens with an exact
    80 × 50 outline, width / height / hole_N_dia in the Sketch panel. Change width to 100 → the outline follows.

**Not verified by hand yet:** everything in this round (only offscreen tests and real-window smoke runs). Bug 5
(keys only working with viewport focus) could not be reproduced offscreen; the fix is the window-wide key filter.

---

## 5. Open Issues & Known Limitations
1. ~~Fix dropped outer border on `IMG_5992.jpg`~~ — **Done** (Phase 2). The frame is three pen strokes whose tapered tips meet end-to-end (~7 px gap); fixed with H/V line closings. Regression tests: `test_img_5992_*` in `tests/test_sketch_ingest.py`, plus `tests/test_ui_smoke.py`.
2. ~~Draw-on-Canvas tools + Undo/Redo in the import dialog~~ — **Done** (Phase 2).
3. ~~Privacy: GPS photos in a public repo~~ — **Done, with owner follow-ups.**
   - EXIF/GPS stripped from `IMG_5991.jpg`, `IMG_5992.jpg`, `tests/fixtures/sample_hand_sketch.jpg` and `IMG_5988.jpeg` (Orientation kept). `IMG_5992.HEIC` / `.avif` (GPS duplicates) removed.
   - History purged with `git filter-repo` over `3ff9b63..main` only (`dc863d0` and `3ff9b63` keep their ids), then force-pushed (`64cdc25` → `621799d`). An exhaustive scan of every blob found only 3 image blobs, none with GPS.
   - **Owner follow-ups:** (a) ask GitHub Support to purge cached views of the old commits `64cdc25` / `3c34dfa` / `40981d2`; (b) clones/forks made before the purge still hold the GPS photos, so treat that location as exposed; (c) local backups `C:\Projects\CAD3DPrint-backup.git` and `C:\Projects\CAD3DPrint-pre-purge.bundle` still contain the originals: keep private, delete when no longer needed.
4. **Test runtime — cause found:** usually ~15–21 s, but some runs take 2–3.5 min with no code change. Every heavy test slows down together; profiling `test_real_hand_sketch_benchmark` (6 s → 174 s) showed 163 s in `_winapi.CreateProcess`: in the slow state **any** process launch on this machine takes ~1 s (even `python -c pass` takes 2 s), most likely antivirus / Defender real-time scanning, and it comes and goes. The pipeline launches Tesseract ~80 times per photo.
   - **Done:** `find_tesseract_executable` now resolves the scoop shim to the real exe (the shim cost a second launch per call), with a test.
   - **Done:** OCR crops are batched: one Tesseract launch per `--psm` config (4, in parallel) instead of ~80 per photo; a photo's OCR now takes ~0.3–1.5 s (was 30–90 s in the slow state).
   - **Owner option:** Defender exclusions for `scoop\apps\tesseract` and `.venv`.
   - Side note: `pytest -q` hides the "N passed" line (`addopts = -q` + `-q` = `-qq`); use `-v` or no flag.
5. **Known issue — holes very close to the border (sketch import):** holes are searched inside the outline eroded by 11 px (`inner_zone` in `_separate_structural_and_text`, `preprocess.py`). A hole whose edge is within ~5 px of the border's inner edge gets clipped open and can be lost or merged into the wall. Not fixed; needs a different inner-zone strategy (e.g. wall-aware masking instead of a uniform erosion).
6. **Label reading (OCR) — improved, still limited by Tesseract on handwriting.** Golden tests
   (`tests/test_label_reading.py`) score each written label as correct / flagged (red "Check value") / wrong / missed:
   - IMG_5992: 80 → bottom edge (horizontal), 50 → right edge (vertical): **2/2 correct** (before: 0/2, both wrong).
   - IMG_5991: 80 → bottom ✓, 20 depth note read and left unbound ✓, 2 of 4 hole labels read 10 ✓; the other two
     read 40 and are **flagged** with 10 suggested (holes of one size must share a diameter); **"50 mm" is missed**
     (its "5" is scribbled over). Nothing wrong drives geometry unflagged (before: `30` and `1` both bound to the
     bottom edge).
   - IMG_5988: its outline has pen gaps and is **not vectorized** (no geometry → nothing to bind). 50 is read; "80" is
     read as **60** (its open-topped 8 has one loop, so the two-loop check cannot fix it): with a hand-measured outline
     the two disagree, so **both are flagged**. "20MM" and "10mm DIA" are missed.
   - Tesseract's confidence is not reliable on handwriting (the wrong "60" scores 0.93), so the sanity check, not the
     confidence, decides what is flagged. Remaining ideas: a vectorizer fix for IMG_5988's outline gaps; reading the
     scribbled "5".
7. **Line endings:** `.gitattributes` pins `*.py` / `*.md` to LF; keep new files LF.
8. ~~Face sketches keep a fixed plane copy~~ — **Done (Phase 3B run 1)**: Sketch on Face stores a `FaceRef` and the
   rebuild moves the sketch with its face (§4 "Phase 3B run 1"). **Remaining limits:** faces are identified by
   geometry against analytic descriptors (no topological naming): a face merged from two features (e.g. a flush top
   made by two extrudes, `UnifySameDomain`), fillet / chamfer / boolean-only faces, drafted side walls (B-spline
   ruled lofts), Through All end caps, symmetric Through All caps and a revolve's flat faces perpendicular to its
   axis are **not linked** (fixed plane, as before). A cap that flips (Normal → Reverse) mirrors off-centre content
   across the profile centroid line (the face is now seen from the other side). Side-face content pivots on the
   line's current start point. Cut orientation relies on the feature's Cut flag.
11. **3B run 1 limitations:** an extrude uses every closed loop of its sketch (no region picking yet). Up to Face
    means the face's plane; non-planar targets are refused. Drafted walls are B-spline surfaces (exact volume; ~0.07 %
    twist when the offset drops a short edge; a concave profile whose offset splits is refused). Revolve has no
    viewport handle (angle is typed). New body: the viewport shows the last active body only (pre-existing rebuild
    behaviour: `BuildResult.shape` is the active body). The Feature panel is not in View → panels. Inspector edits
    of solids have no preview (use the panel).
12. **3B run 2 limitations:** chamfer is equal-distance only (two-distance / distance-angle are in the backlog).
    Holes are cut at sketch circle centres / points only (no hole on a non-planar face; Pick Face refuses it). The
    stricter validity check after fillet / chamfer refuses results OpenCascade marks invalid (plain message). Picked
    edges: a hole's rim is found again after a size / type change only if the picked circle was a hole rim (its
    centre is off the face's material) and the concentric circle on that face nearest in radius is again a hole rim
    (a tie, or a suppressed / deleted hole → reported missing; an outer rim is never taken instead). Edges of faces made only by a fillet /
    chamfer / boolean have no face links and rely on the geometry fallback. Changing the edge set of an older
    index-based fillet turns it into a picked one and drops any seam index it named. The hole count in the panel /
    Inspector is a number of positions; how many were actually cut is in the status ("Cut N hole(s)", amber if some
    miss the body). A concave fillet's highlighted edge can hide behind the preview. UI picking is tested offscreen by
    driving the selection handler; real-window picking is only covered by the hand test. The rebuild's "Filleted N
    edge(s)" of an older index-based fillet counts seam indices the panel leaves out. The panel's pick model and
    hover filter are set when the panel opens (a body change mid-session is not re-shown).
    **Behaviour change from the `_profile_center` fix:** a saved document whose extruded profile has several
    separate loops, with a face sketch on a cap that has since flipped (Normal → Reverse), places that sketch's
    content differently than before (the flip pivots on the true area centroid now, not the last loop's).
9. **Sketch-mode limitations left after 3A.5:** while editing an existing sketch the full current model is shown (not rolled back to before the sketch); the plane grid is hard to see through a solid whose face lies exactly on the sketch plane (the sketch itself is always visible via the overlay layer). Patterns are plain copies (count / spacing not editable afterwards — linked patterns are in 3B). Trim / extend work on lines, arcs and circles only (not ellipses / splines); the circular-pattern center is the sketch origin when chosen through the dialog. Glyphs are laid out in mm, so they re-space on the next edit after a zoom, not during it. The interaction is covered by offscreen tests and a real-VTK smoke run, but has not been tried by hand on a high-DPI screen.
10. **Fix-round limitations:** the right-click menu decides "fits" by reference types (plus: no H / V again on a line that already has one); a fitting constraint can still be refused by the solver as redundant / conflicting (reported in the panel as before). Drive-mode import leaves hole *positions* free (only their diameters are dimensioned): add position dimensions in the sketcher if they matter. Drive mode is not the API default (`ingest_to_part_document` keeps `"proportional"` so older callers / tests are unchanged). The tool panel takes 2 rows (~160 px) at 1380 px width; on very small screens it takes 3. A long command-line prompt is clipped (full text in its tooltip). The 3D view stays orbit-free only while sketching (right-drag pans there).
13. **Fixed (2026-12-22): unticking a body in Feature History could crash the app.** The tick box rebuilt the tree while Qt was
    still handling the ticked row. `FeatureTreeWidget.show_body_state` now changes the existing row (`tests/test_body_visibility.py`).
    Rule: never call `refresh` from an `itemChanged` signal of the same tree.

---

## 6. Roadmap
- **Phase 1, Phase 2, Phase 3A, Phase 3A.5 + hand-test fix round — Done** (hand-tested, approved, pushed).
- **Done (hand-tested, approved, pushed) — paper-sketch label reading** (`sketch_ingest/label_ocr.py`,
  `ocr_dimensions.py`; Tesseract + OpenCV only). Per-label blobs with sketch lines removed, several orientations
  and preprocess variants per blob, whitelisted `--psm 7/8/6` reads batched into one Tesseract launch per config;
  parser splits number / unit / DIA / Ø / R and fixes letter→digit confusions only inside the number; an OpenCV
  glyph check (two stacked loops = 8, thin bar = 1); placement drives binding; a sanity check marks reads that do
  not fit the drawn proportions (or that disagree with similar holes) as red **"Check value"** with a suggestion
  ("Use Suggested Value" in the review dialog; `SketchToCadBinder` ignores such reads). Results: §5 item 6.
- **Phase 3B run 1 — Done (hand-tested, approved 2026-12-07, pushed):** items 1 (Extrude) and 2
  (Revolve) plus §5 item 8 (face sketches follow their face). See §4.
- **Phase 3B run 2 — merged into `holes-and-edges`, awaiting the owner's hand test:** items 3 (**hole wizard**:
  simple / counterbore / countersink, M2–M8 clearance / tap / heat-set insert presets, click placement on a face) and
  4 (**fillet / chamfer on picked edges** with live preview and persistent edge references). See §4.
- **Solid parts from sketches** (`docs/SOLIDS_PLAN.md`): form, box, cylinder, bent bracket, cone, pyramid and rim or head are built.
- **Phase 3B run 3** (Shell, Mirror, Linear / Circular pattern, Measure and Offset Plane are built on `cad-stage-2`, awaiting the hand test): items 5 (**Shell**, **Mirror / Linear /
  Circular pattern** of features) and 6 (**Measure** tool, **reference planes**: offset, through 3 points). Every
  feature: editable from the history tree, rebuilds downstream, a clear error, undo works. Also from 3A.5: **linked
  sketch patterns** (editable count / spacing) and rolling the model back while editing an older sketch (§5 item 9).
- **Base Drawing Studio & Local AI Harness (active):**
  - **Phase A (committed & pushed to `origin/main` as `2ccd345`):** managed local-only `llama-server` + quantized `Qwen3-VL` GGUF engine in `sketch_ingest/local_ai/` (`catalog.py`, `hardware.py`, `downloader.py`, `runtime.py`, `settings.py`), strictly `127.0.0.1` loopback, persistent opt-in with AI Disclosure & Accuracy Warning, OpenCV + Tesseract retained as non-AI fallback.
  - **Phase B (committed & pushed to `origin/main` as `f330f5b`):** `sketch_ingest/preprocess.py` (vertical ruled-line cleanup, orientation & view segmentation helpers), `sketch_ingest/blueprint.py` (`DrawingBlueprint`, reconciliation, verifier, `IngestResult` adapter), `sketch_ingest/vlm_harness.py` (4-stage Set-of-Mark VLM harness + non-AI fallback adapter), and `tests/test_drawing_blueprint.py`.
  - **Phase C (committed & pushed to `origin/main` as `baf4ec4`):** `sketch_ingest/design_variants.py` (V1–V4 drawing versions & 3D-print practical suggestions engine), `corner_styles` fillet/chamfer emission in `sketch_ingest/blueprint.py`, package exports in `sketch_ingest/__init__.py`, and `tests/test_design_variants.py`.
  - **Phase D (WIP, committed & pushed to `origin/main` as `c17cb03` — untested beyond import check):** `sketch_ingest/studio_render.py` (GUI-free 2D blueprint SVG renderer), `ui_desktop/local_ai_settings_dialog.py` (opt-in toggle, AI Disclosure & Accuracy Warning, hardware detection, SHA-256-verified downloads), `ui_desktop/drawing_studio_dialog.py` (Base Drawing Studio workbench), and `ui_desktop/main_window.py` menu/toolbar integration. **Remaining:** write `tests/test_ui_drawing_studio.py`, run tests, review/fix known caveats (incl. preserving `cross_view_mismatch` conflicts on edits), and build look-over SVG/HTML/screenshot preview — see `docs/SESSION_LOG.md`.
- **Backlog** (not scheduled):
  - **Chamfer types** — two distances, and distance + angle (run 2 has equal distance only).
  - **IMG_5988 gapped-outline detection** — its outline has pen gaps and is not vectorized, so its labels have nothing
    to bind to (§5 item 6).
  - **Decide on removing `pytesseract` from `pyproject.toml`** — no longer imported (Tesseract runs as a batched
    subprocess from `sketch_ingest/label_ocr.py`).
- **Phase 3C — print tools** (stage 4, `docs/PRINT_TOOLS_PLAN.md`): print checks, raised and cut text, and printable threads are built on `print-tools`,
  awaiting the click tests.
- **Phase 3C.2 — Lay Flat and Move/Rotate:** built on `print-tools`, awaiting click tests H and I. Lay Flat is no history step: it is only how the part stands
  for the print checks and the STL and 3MF exports.
- **Phase 3D — polish:** the basics are built on `ui-polish` (see §0 point 4); the new layout waits for the owner's pick.
