# Overnight run, 2026-12-22

Each goal is on its own branch, built on the one before. Nothing is pushed and `main` is untouched.

| Goal | Branch | State |
|---|---|---|
| 1. Merge of holes and edges | `holes-and-edges` | committed |
| 2. Fix the 3 failing text-reading tests | `text-reading-fixes` | done, all tests pass |
| 3. Stage 2 CAD tools | | not started |
| 4. Small frame, leg and front view sketches | | not started |

## Goal 1: the merge
- **The merge was not committed when I started** (git was still in the middle of it). While I was running the tests, your
  other Claude session "Holes-and-edges branch merge" committed it as `b9a174d`. I checked that commit: it is a proper merge of both
  branches.
- **My commit `5cb8ebc` has a wrong title.** It says "Merge remote-tracking branch ..." but it only adds this file. I left it,
  because the rules say never to rewrite history.
- **I work in a separate folder**, `.claude/worktrees/overnight`, because two other Claude sessions were open in the
  project folder. The project folder itself stays on `holes-and-edges`. How to try a branch: see "How to test" below.
- **Tests:** 8502 tests, 8499 passed, 3 failed. The 3 are the known text-reading tests that goal 2 is about:
  `5992` and `5991` in `test_label_reading`, and `test_harness_settings_routing_and_non_ai_fallback`.
- You have not hand-tested this part yet: use the "Phase 3B run 2" checklist in `HANDOFF.md` §4.

## Goal 2: the 3 failing text-reading tests
**Done: 8506 tests, all pass** (8502 from before plus 4 new ones). No test was changed, weakened or skipped.

What was wrong, and the fix (`sketch_ingest/label_ocr.py`):
- **"80 mm" was not read** on one photo because the wavy "mm" spoiled the read of the digits beside it. The number and the unit
  are now also read apart and joined again. That only counts when the rest reads as a clean unit and every digit has its own
  drawn character, so digits are never made up.
- **"50" was read as "56"** on another photo. A drawn loop that fills the whole character is now taken as a 0: the loop of a 6
  or 9 leaves room for its tail. A digit with two loops, one above the other, is an 8 also when it was read as a 3.
- **Found on the way:** Tesseract got very slow when the computer was busy (11 seconds instead of 0.1), because its own threads
  waited for each other. Each launch now uses one thread. The reads are the same.

Only tested on this computer (Linux, Tesseract 5.5.6), not on Windows.

Not done: text written upright along an edge (turned by 90 degrees) is read as before, without the split.
