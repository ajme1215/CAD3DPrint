# CLAUDE.md

Start by reading **`GEMINI.md`** (standing rules, stack, architecture) and **`HANDOFF.md`** (current status, code map,
how to run, known issues, roadmap / next task). They are the source of truth; this file only repeats the hard rules.

## Claude's role: reviewer
Since 2026-12-26 (owner's decision) **agy (Google Antigravity) is the main programmer and Claude reviews.** Read agy's changes, run the tests, and report bugs, broken rules and missing tests in plain
words, the worst first. Do not change agy's code unless the owner asks. Check that nothing outside the task was changed, above all rules and tests that already existed.

## Hard rules
- **Local AI is allowed across the whole program, cloud AI never** (owner's decision, 2026-12-22; replaces the old
  "zero AI" rule). Drawing ingest uses it today and assistance in the CAD section may use it too.
  - AI runs **only on the user's own computer** (`llama-server` on `127.0.0.1`, files under
    `%LOCALAPPDATA%\CAD3DPrint\local_ai\`). **Never send user photos, drawings, parts or CAD files online.** The
    internet is only for runtime and model downloads the user starts. No cloud AI packages
    (`test_no_cloud_ai_packages_or_imports`).
  - The geometry kernel (`cad_core/`, `print_export/`) stays deterministic: AI sits on top of it and proposes edits
    through the normal feature operations; it is never imported by the kernel
    (`test_cad_core_has_zero_ui_or_ai_imports`).
  - Drawing-ingest AI is a toggle: **off** by default, a warning about AI use before it is first enabled, then on until
    the user turns it off in Settings. The non-AI OpenCV + Tesseract reader stays available, and every AI read goes
    through the deterministic checks.
- **Use the venv Python** for everything: `.\.venv\Scripts\python.exe` (app: `.\.venv\Scripts\python.exe -m ui_desktop.app`).
- **`.\.venv\Scripts\python.exe -m pytest -v` must pass** after every change and before any commit. Never disable or
  weaken a failing assertion; keep existing comments and docstrings.
  Docs-only commits (only `*.md` files changed) may skip the full pytest run. `scripts/run_tests.py` runs the same tests
  in several processes and is much faster (`HANDOFF.md` section 2).
- **Private photos:** a hosted AI (Claude, Gemini, any other) never opens the owner's sketch photos or screenshots, and
  neither they nor sizes read from them go into git. Details: `GEMINI.md` section 1. Give this rule to every subagent.
- **No commit or push without the owner's approval.** Never rewrite history or force-push without explicit OK.
- Keep files LF; strip EXIF/GPS from any image before adding it (the repo is public).

## Team workflow
Only when the owner asks for it by name, since agy is the main programmer now. Where the steps below say `main`, ask the owner
which branch to start from and merge into (`HANDOFF.md` section 1 names the newest one).

Use this whenever the owner says **"team mode: <task>"**. That phrase is the explicit request to use subagents, and it
approves the local commits on slice branches plus the local merge to `main` that steps 2-5 need. Pushing still needs
the owner's approval (step 6). All the hard rules above apply to every agent.
1. **PLAN.** The lead (Claude) splits the task into slices by module (`cad_core` / `ui_desktop` / `sketch_ingest` /
   `tests`). Each slice gets:
   - the files it owns;
   - clear interfaces: the signatures, data shapes and behaviour other slices rely on;
   - its own tests.

   The lead shows the owner the plan and waits for the go-ahead before BUILD.
2. **BUILD.** One subagent per slice, all in parallel. Each works in its own git worktree and branch
   (`.claude/worktrees/`) and gets its own tests green with `.\.venv\Scripts\python.exe -m pytest -v`, run from inside
   the worktree so the worktree's code is the one imported.
3. **PEER REVIEW.** A different subagent reviews each slice; reviewers report only and never edit. Also run
   `gemini -p "Review this diff for bugs. Report only, do not edit."` on the combined diff of all slices. If gemini
   fails or isn't authenticated (it is installed but not signed in: Google blocked the CLI login), use a second
   Claude subagent reviewer on the combined diff instead.
4. **FIX.** The slice's original owner fixes the accepted findings. The lead lists every rejected finding with the
   reason.
5. **MERGE.** The lead merges the slices to `main`, resolves any conflicts and runs the full
   `.\.venv\Scripts\python.exe -m pytest -v`, which must pass. Then the lead removes the worktrees and their branches.
6. **STOP** for the owner's hand test. Push only after the owner approves.

**Never let two agents edit the same files at once.** Every file belongs to exactly one slice. Shared files
(`HANDOFF.md`, `CLAUDE.md`, `GEMINI.md`, `pyproject.toml`, `tests/conftest.py`) are edited only by the lead, after the merge.
If a slice needs a change in another slice's file, it asks the lead rather than editing that file.
