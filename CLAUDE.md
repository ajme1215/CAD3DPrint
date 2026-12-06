# CLAUDE.md

Start by reading **`GEMINI.md`** (standing rules, stack, architecture) and **`HANDOFF.md`** (current status, code map,
how to run, known issues, roadmap / next task). They are the source of truth; this file only repeats the hard rules.

## Hard rules
- **Zero AI / ML.** Never add AI, ML, neural-network or LLM packages to code or dependencies (no torch, tensorflow,
  onnx, sklearn, openai, anthropic, transformers, ...). Enforced by `test_zero_ai_dependencies_installed`.
- **Use the venv Python** for everything: `.\.venv\Scripts\python.exe` (app: `.\.venv\Scripts\python.exe -m ui_desktop.app`).
- **`.\.venv\Scripts\python.exe -m pytest -v` must pass** after every change and before any commit. Never disable or
  weaken a failing assertion; keep existing comments and docstrings.
- **No commit or push without the owner's approval.** Never rewrite history or force-push without explicit OK.
- Keep files LF; strip EXIF/GPS from any image before adding it (the repo is public).
