# CAD3DPrint: standing rules (read this first, every session)

This file holds the rules that do not change from day to day. **Then read `HANDOFF.md`**: where the project stands, the code map, how to
run and test it, known problems, and what to do next. Those two files are enough to start.

**The owner is not a programmer.** Talk in plain words, give exact click-by-click or copy-paste steps, a few at a time, and do the git
work yourself instead of asking the owner to. Say honestly what was not tested.

**Who does what (owner's decision, 2026-12-26):**
- **agy (Google Antigravity) is the main programmer.** It writes the code, on a branch of its own.
- **Claude is the reviewer.** It reads the changes and reports; it does not change agy's code unless the owner asks.
- **The owner decides.** The main programmer changes only what the owner asked for in the current task. Without such a task: read, run, report and propose, but change nothing. A list in a
  document, such as the next steps in `HANDOFF.md`, is a proposal and not a permission.
- Never change the rules in this file or in `CLAUDE.md`, a test that already exists, or anything outside the task, unless the owner says so. If you find something else that is wrong, report it.
- The way of a change: the owner's task, a branch, all tests, the owner's OK to push the branch, a pull request, Claude's review, fixes, the owner's click test, and only then the owner's
  OK to merge. The programmer never merges its own work.

## 1. Rules that must never be broken
1. **AI only on the user's own computer, never in the cloud** (owner's decision, 2026-12-22; it replaced an older "zero AI" rule that old text and commits still mention).
   - Never send the user's photos, drawings, parts or CAD files anywhere. No cloud AI or cloud OCR service, no cloud AI package
     (`test_no_cloud_ai_packages_or_imports`). The internet is only for model and runtime downloads that the user starts, checked against a pinned SHA-256.
   - The local model is a `llama-server` program on `127.0.0.1` with Qwen3-VL files (`sketch_ingest/local_ai/`). Use it instead of adding a Python AI package; ask the
     owner before adding any such package.
   - Reading drawings with AI is a switch: **off** at first, a warning before it is turned on, then on until the user turns it off in Settings. The reader without AI
     (OpenCV + Tesseract) stays available. The AI helper line has a switch and a warning of its own.
2. **You, a hosted AI, never open the owner's private photos.** That is everything in `Sketch Pics/` and `ScreenshotsExcludeFromGithub/`, and `10Holes*`: no photo, crop, cleaned-up
   copy, or screenshot that shows one. Only the local model reads them. Neither they nor sizes read from them ever go into git, a commit message, a test or a document. When you
   need a picture, draw a made-up sheet (`tests/solid_sheets.py` shows how). Give this rule to every subagent.
3. **The geometry is deterministic.** `cad_core/` and `print_export/` give the same part for the same input and never import AI, Qt, VTK or window code
   (`test_cad_core_has_zero_ui_or_ai_imports`). AI only proposes; the user sees a preview and accepts; the change runs as a normal feature.
4. **Never guess a size.** What is not written or not said is asked for. What is not understood is refused with a reason. No silent defaults for sizes of a part.
5. **Git.** The repository is **public**.
   - No commit and no push without the owner's approval. When the owner approves a task with commits in it, that covers small local commits for that task, not a push.
   - Never commit to `main`, push it or merge into it without the owner's explicit OK. Never rewrite history, never force a push.
   - Never push branches named `backup/*` or the file `old-branches.bundle`: they hold sizes from private sketches.
   - Before every push, look through each new commit for photos, private files, sizes from private sketches, and personal details.
   - Any image that is added: JPEG or PNG, with EXIF and GPS removed. Check by reading the EXIF, not by eye.
6. **Tests.** All tests pass before a commit (how: `HANDOFF.md` section 2). Never disable, skip or weaken a test to make it pass. A bug fix starts with a test that fails.
   Commits that change only `*.md` files may skip the test run.
7. **Do not lose the user's work.** Every change of a part is one undo step. Files are written whole or not at all (`cad_core/files.py`). Old `.cadproj.json` files must keep opening.

## 2. How to work here
- Use the Python of the project's `.venv` for everything: `.\.venv\Scripts\python.exe` on Windows, `.venv/bin/python` on Linux.
- **Windows is the product; Linux is a bonus** and is where the work was done and tested so far. Write code that runs on both.
- One logical step per commit, with its tests. Before you stop, leave a clean commit and bring `HANDOFF.md` up to date: change its text, do not add a diary to it.
  Older detail goes to `docs/HISTORY.md`.
- For a new feature: a short plan first, the owner's OK, then build in small steps, then Claude's review, then a short click test for the owner in
  `docs/CLICK_TESTS.md`. Then stop until the owner has answered.
- Put logic in modules without a window, with unit tests; the Qt files only show it.
- Units: everything inside is millimeters. Inches are exactly 25.4 mm (`cad_core/units.py`).
- Words in the program are plain and short. `tests/test_ui_plain_words.py` checks some of that.
- `*.py` and `*.md` files have LF line endings (`.gitattributes`). Keep the comments and docstrings of code you do not change.
- Do not ask the owner for more sample sketches, and do not tune the AI helper to the owner's own ten sentences.

## 3. The parts of the program
Python 3.12. OpenCascade (`cadquery-ocp`) for solids, SciPy for the sketch solver, PySide6 (not PyQt) and VTK for the window, OpenCV and Tesseract for paper sketches.
Exact versions: `pyproject.toml`.

| Folder | What it is | May import |
|---|---|---|
| `cad_core/` | sketch solver, solids, history, sizes, undo | nothing else of the project |
| `print_export/` | mesh check, 3MF / STL / STEP export, print checks, printer list | `cad_core` |
| `sketch_ingest/` | paper sketch to part, with and without AI; `local_ai/` starts the local model | `cad_core` |
| `assistant/` | the AI helper: a typed sentence becomes a checked order | `cad_core`, and `local_ai` and `size_text` of `sketch_ingest` |
| `ui_desktop/` | the window | all of them |
| `tests/`, `scripts/`, `docs/` | tests, small command line tools, plans and click tests | |

`HANDOFF.md` section 3 has the map of the files. `CLAUDE.md` repeats the hard rules for Claude Code and describes its "team mode".
