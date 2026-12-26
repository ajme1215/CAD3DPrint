# CAD3DPrint — Session Log (Base Drawing Studio & Local AI Rewrite)

Handover log for the Base Drawing Studio & managed local-only VLM harness session (Phases A–D), written for the next engineer taking over on branch `main`.

- **Repository:** `https://github.com/ajme1215/CAD3DPrint.git` (public)
- **Branch:** `main`
- **Target platform:** Windows 11, Python 3.12 (`cadquery-ocp==7.9.3.1.1`, `vtk==9.6.2`, `PySide6`, `numpy`, `scipy`, `opencv-python`, local Tesseract OCR)
- **Note on this environment:** Commands in this session ran on a remote Linux VM (Ubuntu 24.04) with a Linux `.venv` for `pytest` and headless Qt/Xvfb testing only.

> **Update 2026-12-22 (later session):** §5 and §6 below are done or replaced. The AI rule now allows local AI in the whole
> program, the drawing reader was rebuilt after a real-model test, and Phase D is tested. See `HANDOFF.md` §1.

---

## 1. Every User Request, in Order

1. **Audit & direction (initial request):**
   > "I am wanting to review this program as it sits now. The non ai handwriting to ingest for the cad side of the software is janky at best. I’m wondering if a small local model with a specific harness would identify measurements and drawings made by humans better. I’d also want suggestions for versions of the drawing and what could make it look better or more practical. Then I want it to be ingested into the cad side. We don’t have to worry about cad just yet. Let’s get the base drawing side down to a T. What is your opinion so far and get we audit this code . You can also use superpower plugin to help assist as it works amazing."
   - Note: the `superpowers` plugin was not connected in this remote session and could not be invoked.

2. **Hardware target, packaging, privacy, and opt-in toggle:**
   > "For number one. My users will assume to have a 4060 and a Ryzen am4 cpu like an 8 core or something similar. I would like it in a perfect world to also be able to work on an older GPU and CPU combo but I’m not married to the idea. I would also like the program we are creating to have everything packaged into one so the user isn’t having to figure out how to set it up and where to download stuff if possible I’d like it to all be packaged in one where during set up, you can download those files so it gets the most current model that we suggest but it still doesn’t go to the cloud with your information."
   > "Number two. yeah let’s update that project rule because I started with hopes that an algorithm could do it but I now realize that’s impossible for what I want. So my middle ground is a local LLM because some users still don’t want to use AI on the cloud. A toggle with a non-AI fallback that’s very rudimentary is OK with me and a warning about AI use for the ingest of the drawing would be great. I want that after that toggle is selected we assume that the user wants to use AI to ingest the drawing until they go into settings and toggle it back off."

3. **2.5D vs. multi-view drawings:**
   > "Honestly it’s gonna depend on user and project. Some are only gonna require that 2.5d but some are gonna need several points of view due to complexity. This app is for 3d printing. So both"

4. **Start Phase A + continuing work at home:**
   > "Design looks great! Let’s start phase A. I have one question. When I get home on PC. Am I gonna be able to ingest the files easily to continue working at home"

5. **Side note (`/btw`):**
   > "/btw When we have a chance on the project we gotta move the orchestrator down to neon. Also this is a windows program"

6. **Push Phase A, start Phase B:**
   > "Commit and push a phase A please. Then let’s move to phase B. If that’s the next step let’s go :)"

7. **Push Phase B, ask about virtualizing a Windows PC:**
   > "Commit and push. Any way we can virtualize a pc so I can see how the app works after a little more work is done. Thinking once the sketch ingest side is complete I’d like a look over . If not that is ok."
   - Committed expectation: once Phase D is done, provide an interactive HTML/SVG preview built from real outputs on the sample photos (`IMG_5988.jpeg`, `IMG_5991.jpg`, `IMG_5992.jpg`) plus headless Qt6 screenshots via Xvfb (streaming a live Windows VM is not supported in this remote sandbox).

8. **Start Phase C:**
   > "Let’s start phase C. Use plugin superpower. Also spin up sub agent if needed but superpower should be able to handle all that management."

9. **Push Phase C, move to Phase D:**
   > "Commit and push phase c and move to d please"

10. **Resume after compaction:**
    > "Can you finish what agy started for this step?"

11. **Cheap commit/push to hand off to Claude:**
    > "Can you cheaply push and commit. Then can you link GitHub and then write me what happened so far. I’m gonna finish steps in my Claude subscription"
    - Done as commit `c17cb03` (Phase D WIP).

12. **This handover request:**
    > "Write docs/SESSION_LOG.md covering this whole conversation, for another engineer taking over. Include:
    > 1. Every request I made, in order, quoting my words where they matter
    > 2. Why we're rewriting, the new architecture, and what replaces what
    > 3. Decisions made, and options we rejected and why
    > 4. What is finished, half done, broken or untested, with file paths
    > 5. The latest test results, copied from a real run
    > 6. The exact next steps you were about to take
    > Don't summarize away problems or dead ends. Leave out passwords, keys and photo location data.
    > Update HANDOFF.md to match, commit both, push, and tell me the branch name and commit hash."

13. **Continue after brief interrupt:**
    > "You can continue if you have enough usage to update so Claude can see"

---

## 2. Why We're Rewriting, New Architecture, and What Replaces What

### Why
The existing deterministic OpenCV + Tesseract paper-sketch pipeline (`sketch_ingest/preprocess.py`, `vectorizer.py`, `label_ocr.py`, `ocr_dimensions.py`) hits fundamental limits on real handwritten sketches:
- `IMG_5991.jpg`: `"50 mm"` is missed (scribbled `"5"`); 2 of 4 hole labels read as `40` (flagged with `10` suggested).
- `IMG_5988.jpeg`: pen gaps break the outer contour so nothing is vectorized; `"80"` is misread as `60` (open-topped 8 has one loop, defeating the two-loop glyph check) with high Tesseract confidence (`0.93`); `"20MM"` and `"10mm DIA"` are missed.
- Only `IMG_5992.jpg` achieves 2/2 correct dimension reads.
- Beyond reading, the old pipeline only produces a raw single-view `IngestResult`—it has no multi-view orthographic support, no drawing variants (V1–V4), and no 3D-printing practicality suggestions.

### New Architecture (4 Phases)
Core CAD (`cad_core/`, `print_export/`, `pyproject.toml`, `.venv`) stays **100% deterministic with zero AI/ML pip dependencies**. Local AI is isolated as an opt-in, managed external binary (`llama.cpp` `llama-server` + quantized `Qwen3-VL` GGUF) stored under `%LOCALAPPDATA%\CAD3DPrint\local_ai\` and reached **strictly over `127.0.0.1` loopback**.

| Layer | New Module(s) | Role / What It Replaces or Extends |
| --- | --- | --- |
| **Phase A — Managed Local AI Runtime** | `sketch_ingest/local_ai/` (`catalog.py`, `hardware.py`, `downloader.py`, `runtime.py`, `settings.py`, `__init__.py`) | Manages Windows Vulkan x64 (with CPU fallback) `llama-server` + `Qwen3-VL` GGUF catalog, hardware detection (RTX 4060 8 GB / older GPU / CPU), resumable SHA-256-verified downloads, loopback-only enforcement, and persistent `QSettings` opt-in with AI Disclosure & Accuracy Warning. |
| **Phase B — Blueprint & 4-Stage VLM Harness** | `sketch_ingest/blueprint.py`, `sketch_ingest/vlm_harness.py`, additions to `sketch_ingest/preprocess.py` | Adds vertical ruled-line cleanup, orientation detection, and candidate view segmentation. Introduces `DrawingBlueprint` supporting both 2.5D single-view and multi-view (Top/Front/Right) orthographic drawings, cross-view reconciliation, and deterministic geometry verification. Adds 4-stage Set-of-Mark VLM harness + zoomed-crop re-read. Wraps existing OpenCV+Tesseract pipeline as the rudimentary non-AI fallback (`ingest_to_blueprint_non_ai`). |
| **Phase C — Variants & 3D-Print Suggestions** | `sketch_ingest/design_variants.py`, `corner_styles` + `_emit_profile_loop` in `sketch_ingest/blueprint.py` | Generates V1–V4 drawing versions from a `DrawingBlueprint`, fastener clearance table, symmetry/wall-margin/thickness/fillet/chamfer suggestions, print metrics, and `VariantStudioBundle`. Adds fillet/chamfer loop emission into the blueprint geometry. |
| **Phase D — Studio UI & SVG Renderer (WIP)** | `sketch_ingest/studio_render.py`, `ui_desktop/local_ai_settings_dialog.py`, `ui_desktop/drawing_studio_dialog.py`, wiring in `ui_desktop/main_window.py` | Adds GUI-free SVG renderer for single views and multi-view orthographic sheets (plus summary rows). Adds Local AI Settings dialog (toggle, disclosure, hardware card, download/verify workers) and Base Drawing Studio workbench (V1–V4 live tabs, suggestions, Set-of-Mark photo overlay, editable dimensions/thickness, checks/conflicts, `.blueprint.json` / `.svg` / 3D CAD export). Wired alongside the existing `SketchImportDialog` (not yet removed). |

**What is NOT replaced:**
- `cad_core/`, `print_export/`, `ui_desktop/sketch_mode.py`, `ui_desktop/solid_panel.py`, `ui_desktop/sketch_import_dialog.py` all remain intact.
- Old OpenCV + Tesseract pipeline stays as the non-AI fallback when the Local AI toggle is off.
- `tests/test_ui_smoke.py::test_zero_ai_dependencies_installed` and `tests/test_modeling.py::test_cad_core_has_zero_ui_or_ai_imports` still enforce zero AI/ML packages in `.venv` and `cad_core/`.

---

## 3. Decisions Made, and Options Rejected & Why

| Decision | Choice Made | Rejected Option(s) & Why |
| --- | --- | --- |
| **AI vs. pure algorithms for handwriting** | Opt-in local VLM (`llama-server` + quantized `Qwen3-VL` GGUF) with deterministic sanity checks + OpenCV/Tesseract fallback. | Pure algorithmic OCR (proven unable to handle real scribbled handwriting like `IMG_5988` / `IMG_5991`). |
| **Local vs. cloud AI** | Strictly local-only (`127.0.0.1` loopback); zero cloud uploads of user photos, drawings, or CAD files. Network used only for user-initiated SHA-256-verified downloads of runtime/weights. | Cloud APIs (`openai`, `anthropic`, cloud OCR) — rejected for privacy; some users refuse cloud AI. |
| **Where AI lives** | Standalone `llama-server` binary + GGUF weights under `%LOCALAPPDATA%\CAD3DPrint\local_ai\` (outside `.venv` and git). | Adding `torch`, `transformers`, `onnx`, `llama-cpp-python` to `pyproject.toml` / `.venv` — rejected to keep core CAD deterministic and lightweight. |
| **Consent & persistence** | Off by default; shows **AI Disclosure & Accuracy Warning** before enabling; persists `use_local_ai` in `QSettings` until user toggles it back off in Settings. | Enabling AI silently, or prompting on every import — rejected per owner request. |
| **Hardware target** | Primary target RTX 4060 8 GB + Ryzen AM4 8-core (Vulkan x64); catalog/detection also covers older GPUs and CPU-only fallback. | GPU-only hard requirement — rejected to keep older machines working. |
| **Packaging / model freshness** | App downloads recommended, current SHA-256-verified runtime + model files on user action in Setup/Settings instead of bundling multi-GB weights in git/installer. | Bundling GGUFs inside the repo or installer — too large and goes stale. |
| **Drawing modes** | Support **both** 2.5D single-view and multi-view orthographic drawings via unified `DrawingBlueprint`. | Supporting only 2.5D or only multi-view — rejected because user needs depend on part complexity for 3D printing. |
| **Core CAD scope** | Focus on Base Drawing Studio (Phases A–D) first; defer further 3D CAD ingest changes until drawing side is solid. | Rewriting CAD modeling / Phase 3B run 2 simultaneously — deferred by owner. |
| **Standing rules update** | Updated `GEMINI.md`, `CLAUDE.md`, `README.md`, `.gitignore`, `HANDOFF.md` in Phase A (`2ccd345`) to document the managed local-only AI exception while keeping core CAD zero-AI. | Silently violating the old zero-AI rule — rejected. |
| **Phase D preview on Linux VM** | Provide interactive HTML/SVG preview + Xvfb Qt6 screenshots for owner look-over. | Streaming a live Windows VM — not possible in this remote sandbox. |

---

## 4. Status by Phase & File Path

### Finished & Pushed
- **Phase A — `2ccd345`** (pushed to `origin/main`):
  - `.gitignore`, `CLAUDE.md`, `GEMINI.md`, `HANDOFF.md`, `README.md`
  - `sketch_ingest/local_ai/__init__.py` (exports all 47 symbols in `__all__`)
  - `sketch_ingest/local_ai/catalog.py`
  - `sketch_ingest/local_ai/downloader.py`
  - `sketch_ingest/local_ai/hardware.py`
  - `sketch_ingest/local_ai/runtime.py`
  - `sketch_ingest/local_ai/settings.py`
  - `tests/test_local_ai.py` (37 tests — passing)
- **Phase B — `f330f5b`** (pushed to `origin/main`):
  - `sketch_ingest/preprocess.py` (vertical ruled-line suppression, `detect_ruled_orientation_deg`, `rotate_image_cw`, `segment_candidate_views`)
  - `sketch_ingest/blueprint.py` (`DrawingBlueprint`, orthographic reconciliation, verifier, `IngestResult` adapter)
  - `sketch_ingest/vlm_harness.py` (4-stage Set-of-Mark VLM harness + zoomed-crop re-read + non-AI fallback)
  - `sketch_ingest/__init__.py`
  - `tests/test_drawing_blueprint.py` (12 tests — passing)
- **Phase C — `baf4ec4`** (pushed to `origin/main`):
  - `sketch_ingest/blueprint.py` (`corner_styles` + `_emit_profile_loop` fillet/chamfer arc/bevel rendering)
  - `sketch_ingest/design_variants.py` (V1–V4 variants, fastener clearance table, symmetry/wall-margin/thickness/fillet/chamfer suggestions, metrics, `VariantStudioBundle`)
  - `sketch_ingest/__init__.py`
  - `tests/test_design_variants.py` (18 tests — passing)

### Half Done / Untested (Committed as WIP in `c17cb03`)
All four Phase D files exist, are pushed on `main` as `c17cb03`, and **pass basic import check under `QT_QPA_PLATFORM=offscreen`**, but have **zero unit/UI tests, no SVG runtime check, no peer review, and no look-over artifacts yet**:
- `sketch_ingest/studio_render.py` (713 lines): SVG renderer (`render_view_svg`, `render_blueprint_sheet_svg`, `export_blueprint_svg`, `format_blueprint_summary_rows`). Uses `abs(hash(...))` for SVG pattern IDs (non-deterministic across runs).
- `sketch_ingest/__init__.py`: exports the 4 new `studio_render` functions.
- `ui_desktop/local_ai_settings_dialog.py` (551 lines): `LocalAiSettingsDialog`, `_LocalAiDownloadWorker`, `_VerifyInstallWorker`.
  - Every name imported from `sketch_ingest.local_ai` was verified to exist in `sketch_ingest/local_ai/__init__.py`'s `__all__`.
- `ui_desktop/drawing_studio_dialog.py` (1425 lines): `BaseDrawingStudioDialog`, `_BlueprintCanvasView`, `_StudioWorker`.
  - **Known bug/caveat to fix:** `_on_thickness_edited` and `_on_dim_table_edited` overwrite `source_blueprint.conflicts` with `verify_blueprint_geometry(...)` only, which can drop `cross_view_mismatch` conflicts on multi-view drawings.
  - Likely minor unused imports to tidy up during review.
- `ui_desktop/main_window.py`: window title updated to `"CAD3DPrint — Standalone Parametric CAD"`; added `act_drawing_studio` (File menu, `Ctrl+Shift+I`), `act_local_ai_settings` (Edit menu), `act_tb_drawing_studio` (toolbar, added to `_sketch_locked`), `_open_drawing_studio_dialog`, `_open_local_ai_settings_dialog`.

### Not Started
- `tests/test_ui_drawing_studio.py` — does not exist yet.
- Phase D peer review.
- Phase D interactive HTML/SVG look-over preview & Xvfb Qt6 screenshots.
- Live Windows 11 end-to-end test with real `llama-server` + `Qwen3-VL` GGUF download/inference.

### Known Dead Ends, Problems & Pre-existing Issues
1. **Unconnected plugins in remote sandbox:** `superpowers` plugin is not connected here and could not be used.
2. **Pre-existing Linux-only test failures (do not weaken/edit these tests):**
   - `tests/test_label_reading.py::test_golden_img_5991_holes_bottom_edge_and_depth_note`
   - `tests/test_label_reading.py::test_golden_img_5988_reads_with_a_hand_measured_outline`
   - `tests/test_ui_smoke.py::test_sketch_import_dialog_draw_tools_snapping_undo_redo_and_3d_build` (Qt `QPoint` rounding on Linux offscreen)
3. **Environment gotchas encountered during Phases A–C:**
   - **Tesseract OpenMP contention:** always run pytest with `OMP_THREAD_LIMIT=1`.
   - **Qt offscreen:** always set `QT_QPA_PLATFORM=offscreen` when running Qt tests without Xvfb.
   - **Command cap (~10 min):** split large pytest invocations if needed.
   - **Phase C bugs found & fixed during peer review** (now covered by `tests/test_design_variants.py`): `AttributeError` in `analyze_design_suggestions`, `cross_view_mismatch` erased, trimmed-edge width binding inflation, non-idempotent fastener clearance, edge-margin outward shift / `hi<lo` / pair grouping / overlaps, symmetry overlaps, fillet/chamfer cutting holes, multi-view thickness desync, style normalization.
   - **Earlier Phase A/B fixes:** `with mgr as base_url` bug, `JsonFileSettingsStore` import path, ruled-line guard regressions (fixed with `min_span=h_span/v_span`).
   - **Canceled test run right before handover:** an earlier `pytest` run (`task-497`, 139 items) was interrupted when the user sent the handover message; a smaller clean run (`task-505`, 71 items) was run right after and is pasted below.
4. **Still pending from Phase 3B / `HANDOFF.md`:**
   - `HANDOFF.md` previously contained a stale line claiming `tests/test_ui_drawing_studio.py` was already added; corrected in this commit.
   - Phase 3B run 2 (hole wizard + fillet/chamfer on picked edges) remains queued after Base Drawing Studio is wrapped up.
   - `IMG_5988.jpeg` gapped-outline vectorization issue remains in the deterministic fallback.

---

## 5. Latest Real Test Results

### Run executed for this handover (`task-505`, 2026-12-22)
Command:
```bash
OMP_THREAD_LIMIT=1 QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_local_ai.py tests/test_drawing_blueprint.py tests/test_design_variants.py tests/test_modeling.py -v --tb=short
```
Verbatim output:
```text
============================= test session starts ==============================
platform linux -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/antigravity/ajme1215/CAD3DPrint
configfile: pyproject.toml
collected 71 items

tests/test_local_ai.py .....................................             [ 52%]
tests/test_drawing_blueprint.py ............                             [ 69%]
tests/test_design_variants.py ..................                         [ 94%]
tests/test_modeling.py ....                                              [100%]

============================= 71 passed in 17.68s ==============================
```

### Phase D import smoke check (run earlier in `task-482`)
Command:
```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -c "import sketch_ingest, ui_desktop.local_ai_settings_dialog, ui_desktop.drawing_studio_dialog, ui_desktop.main_window; print('ok')"
```
Output: `ok` (exit code 0).

### Earlier Phase C verification (before `baf4ec4`, not re-run after `c17cb03`)
- 121 passed across `test_design_variants` (18), `test_drawing_blueprint` (12), `test_local_ai` (37), `test_sketch_ingest` (18), `test_sketch_editing` (25), `test_modeling` (4), `test_ui_smoke` (7, excluding `test_sketch_import_dialog_draw_tools_snapping_undo_redo_and_3d_build`).

### Not run yet
- `tests/test_ui_drawing_studio.py` (does not exist yet).
- Full `pytest -v` (including `slow` click matrix) has **not** been run on `c17cb03` or on Windows 11.

---

## 6. Exact Next Steps (Where We Left Off)

1. **Create `tests/test_ui_drawing_studio.py`** (LF line endings, offscreen, zero network):
   - AST boundary test on `sketch_ingest/studio_render.py` (forbid `PySide6`, `PyQt`, `vtk`, `OCP`, `cv2`, `torch`, `onnx`, `transformers`, `openai`, `anthropic`, `llama_cpp`, etc.).
   - SVG tests: V4 rounded plate (`<path` with ` A ` arcs, 4 hole circles, `"80 mm"`/`"50 mm"` text); `export_blueprint_svg` writes LF file; Top/Front/Right multi-view sheet contains all three view IDs and conflict counts; L-bracket internal fillet + chamfers; `light`/`dark`/`auto` themes; invalid theme raises `ValueError`; `format_blueprint_summary_rows`.
   - `LocalAiSettingsDialog` tests (isolated with `LocalAiSettingsManager(JsonFileSettingsStore(tmp_path/"prefs.json"))`, fake RTX 4060 `HardwareProfile`, `set_custom_data_dir(tmp_path)`): default OFF; declining `disclosure_confirm_fn` stays OFF; accepting persists ON across a new manager; tier/engine selection persistence; fake `install_fn` emitting `DownloadProgress` → 100% finished; cancellable fake `install_fn` raising `DownloadCancelledError`; verify worker returns `False` when missing; toggle OFF shows fallback banner; call `wait_for_idle()`.
   - `BaseDrawingStudioDialog` tests: load plate blueprint → recommends `v4`; switching V1–V4 updates `lbl_metrics_bar`; fillets vs. chamfers mutually exclusive; editing thickness / dimension table regenerates variants; multi-view `cmb_active_view` has All + 3 views; mock VLM harness (`DrawingIngestHarness(vlm_client=mock)`) with `load_image_paths([IMG_5991])` + `analyze_loaded_photos()` + `wait_for_idle()` populates blueprint & overlay; `LocalAiSetupRequiredError` triggers `setup_prompt_fn` (`"cancel"` / `"fallback"`); `save_blueprint_to` / load & `export_svg_to`; `build_3d_part()` produces `generated_document.last_build.success == True` and ~80×50×20 bbox.
   - `CadMainWindow(init_vtk=False)` tests: has `act_drawing_studio`, `act_local_ai_settings`, `act_tb_drawing_studio`; File menu still has sample loaders; `panel_actions` unchanged (don't alter View menu).
2. **Run tests** (watch for `QThread: Destroyed while thread is still running`):
   ```bash
   OMP_THREAD_LIMIT=1 QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest \
     tests/test_ui_drawing_studio.py tests/test_design_variants.py \
     tests/test_drawing_blueprint.py tests/test_local_ai.py \
     tests/test_handtest_fixes.py tests/test_sketch_ingest.py \
     tests/test_sketch_editing.py tests/test_modeling.py tests/test_ui_smoke.py \
     -k "not test_sketch_import_dialog_draw_tools_snapping_undo_redo_and_3d_build" -v --tb=short
   ```
3. **Review & fix Phase D WIP caveats:**
   - Preserve `cross_view_mismatch` conflicts in `BaseDrawingStudioDialog._on_thickness_edited` and `_on_dim_table_edited` instead of overwriting `source_blueprint.conflicts` with `verify_blueprint_geometry(...)` only.
   - Check SVG arc `sweep_flag` and `QPainterPath.arcTo` sweep signs against real rendered output.
   - Remove unused imports, verify Windows path handling (`pathlib`) and thread shutdown in `accept()`/`reject()`/`closeEvent()`.
   - Re-run tests after any fixes.
4. **Build look-over preview & screenshots** (outside repo or gitignored):
   - Generate real `prepare_harness_image` overlays for `IMG_5988.jpeg`, `IMG_5991.jpg`, `IMG_5992.jpg`, plus realistic blueprints, `generate_drawing_variants`, and SVGs (including a multi-view L-bracket).
   - Capture Qt6 screenshots via `xvfb-run -a -s "-screen 0 1440x960x24"` with `QT_QPA_PLATFORM=xcb` (`LocalAiSettingsDialog` with RTX 4060 profile, Studio 2.5D V4 + Suggestions tab, Studio multi-view + Dimensions/Checks tab).
   - Package an interactive HTML/SVG preview for owner review.
5. **Windows hand-test & Phase D sign-off:**
   - Verify LF line endings (`git diff --check`), do not alter `pyproject.toml`, `cad_core/`, or the pre-existing Linux-only failing tests.
   - On Windows 11, test real `llama-server` + `Qwen3-VL` download, loopback inference, Studio workflow, and 3D build before starting Phase 3B run 2 or further CAD ingest changes.
