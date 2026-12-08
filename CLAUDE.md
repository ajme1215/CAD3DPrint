# CLAUDE.md

Start by reading **`GEMINI.md`** (standing rules, stack, architecture) and **`HANDOFF.md`** (current status, code map,
how to run, known issues, roadmap / next task). They are the source of truth; this file only repeats the hard rules.

## Hard rules
- **No AI/ML in the core pipeline.** Never add AI, ML, neural-network or LLM packages to the core code or its
  dependencies (no torch, tensorflow, onnx, sklearn, openai, anthropic, transformers, ...); enforced for the core
  install by `test_zero_ai_dependencies_installed`. A future optional **LOCAL** AI assist (e.g. PaddleOCR / TrOCR for
  handwritten labels) is allowed, **off by default**, with all reads still passing the sanity check. **Never upload
  user photos online.**
- **Use the venv Python** for everything: `.\.venv\Scripts\python.exe` (app: `.\.venv\Scripts\python.exe -m ui_desktop.app`).
- **`.\.venv\Scripts\python.exe -m pytest -v` must pass** after every change and before any commit. Never disable or
  weaken a failing assertion; keep existing comments and docstrings.
  Docs-only commits (only `*.md` files changed) may skip the full pytest run.
- **No commit or push without the owner's approval.** Never rewrite history or force-push without explicit OK.
- Keep files LF; strip EXIF/GPS from any image before adding it (the repo is public).

## Team workflow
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
