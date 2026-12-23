# CAD3DPrint — Standing Project Rules & Architecture

## 0. Start Here — Current Status, Resume Point and Who Leads
- **Current status, code map, known issues, roadmap and the exact resume point are in `HANDOFF.md`** (§0 cold-start
  checklist, §6 "NEXT"). Read it before any work; this file holds only the standing rules and the architecture.
- **Gemini may act as lead, or as the sole developer, when Claude's credits run out.** Pick up from the resume point in
  `HANDOFF.md` and follow the same rules as Claude (this file and `CLAUDE.md`):
  - **No push without the owner's hand test and approval.** No commit without the owner's approval either (a
    standing request such as "team mode" in `CLAUDE.md` approves only the local commits it names).
  - **Small commits:** one logical step per commit, with the suite green first (§4); before stopping, leave a clean
    commit and update the resume point in `HANDOFF.md`.
  - **Local AI only, cloud AI never, and the geometry kernel stays deterministic** (§1); never upload user photos online.
  - Use the venv Python; never rewrite history or force-push without the owner's explicit OK.

## 1. Local AI Everywhere, Cloud AI Never
Owner's decision, 2026-12-22. It replaces the old "zero AI / ML" rule.
- **Local AI is allowed across the whole program:** drawing ingest today, and assistance in the CAD section.
- **It must run on the user's own computer.** Never send the user's photos, drawings, parts or CAD files to the cloud (no
  cloud OCR or AI services, no cloud AI packages). The internet is only for runtime and model downloads that the user
  starts, checked against a pinned SHA-256. Enforced by `test_no_cloud_ai_packages_or_imports` in `tests/test_ui_smoke.py`
  and by the loopback guard in `sketch_ingest/local_ai/runtime.py`.
- **The geometry kernel stays deterministic** (`cad_core/`, `print_export/`): the same input always gives the same part. AI
  assistance sits on top: it proposes edits, the user accepts them, and they run as normal feature operations. The kernel
  never imports AI code (`test_cad_core_has_zero_ui_or_ai_imports` in `tests/test_modeling.py`).
- **How it runs today (`sketch_ingest/local_ai/`):** a standalone `llama.cpp` `llama-server` (Windows Vulkan x64, CPU
  fallback) and quantized `Qwen3-VL` GGUF files under `%LOCALAPPDATA%\CAD3DPrint\local_ai\` (outside `.venv` and git),
  reached **only over `127.0.0.1`**. Prefer this shared runtime over adding a Python ML package to `pyproject.toml`; ask the
  owner before adding one, because it makes the install much larger.
- **Drawing ingest toggle:** AI is **off** by default, shows an **AI Disclosure & Accuracy Warning** before it is first
  enabled, then stays on (`QSettings`) until the user turns it off in Settings. The non-AI OpenCV + Tesseract reader stays
  available, and every AI read goes through deterministic geometry checks.

## 2. Environment & Deterministic Stack (Windows 11, Python 3.12)
- **Python virtualenv:** `.\.venv\Scripts\python.exe`
- **Launch Desktop GUI:** `.\.venv\Scripts\python.exe -m ui_desktop.app`
- **Core dependencies (`pyproject.toml`):**
  - **B-Rep Kernel:** OpenCascade via `cadquery-ocp==7.9.3.1.1`
  - **3D Viewport:** `vtk==9.6.2`
  - **Desktop GUI (Qt 6):** `PySide6` (`PySide6>=6.8,<6.13`; note: use `PySide6`, not `PyQt6`)
  - **Numericals & Geometry:** `numpy`, `scipy`
  - **Image Processing:** `opencv-python` (`cv2`)
  - **OCR:** local Tesseract OCR binary, run directly as a batched subprocess by `sketch_ingest/label_ocr.py` (`pytesseract` is still listed in `pyproject.toml` but no longer imported); Windows auto-discovery in `sketch_ingest/ocr_dimensions.py`; locally installed at `C:\Users\Aaron\scoop\shims\tesseract.exe` with `eng.traineddata` under `C:\Users\Aaron\scoop\persist\tesseract\tessdata`)
- **Canonical Units:** Internal geometry is strictly millimeters (`mm`) with lossless `mm` ↔ `in` (`25.4`) conversion handled via `cad_core.units`.

## 3. Repository Architecture
- **`cad_core/`** — Parametric B-Rep modeling engine & 2D solver:
  - `units.py`: `Unit`, `Length`, `Angle`, `DocumentUnits`
  - `sketch/`: `entities.py`, `constraints.py`, `solver.py` (SciPy `least_squares` with active-variable pruning & bounded `max_nfev`; `analyze_dof` per-point/radius freedom), `wire_builder.py` (OpenCascade wire/face reconstruction)
    - Phase 3A sketch mode (GUI-free): `draw_tools.py` (shared draw-tool roles, snapping, Shift H/V, previews, arc/slot geometry), `picking.py` (camera ray -> plane picking), `editor.py` (`SketchEditSession`: shapes -> entities + constraints, solve/rollback, dimensions, undo), `tool_state.py` (Select / Draw / Dimension state machine)
  - `undo.py`: generic `UndoHistory` (import dialog, sketch session, main-window document history)
  - `modeling/`: `planes.py` (datum / face planes, plane <-> world transforms, ray intersection, camera pose), `features.py`, `operations.py`, `document.py` (`PartDocument` feature tree & `.cadproj.json` persistence)
    - Phase 3B solids (GUI-free): `solid_ops.py` (`extrude_profile`: blind / through all / up to face, normal / reverse / symmetric, draft; `revolve_profile`), `references.py` (`FaceRef`, face provenance `identify_faces`, face-following `FaceMatcher.resolve`), `errors.py` (`FeatureError`, user-facing build failures), `feature_edit.py` (`SolidFeatureSession`: create / edit an Extrude or Revolve on a document copy with preview; depth-arrow math)
  - `tessellation.py`: adaptive B-Rep-to-triangle-mesh conversion (`tessellate_shape`)
  - `sample_parts.py`: built-in parametric test bracket (`create_mounting_bracket_document`)
- **`print_export/`** — 3D printing validation & exporters:
  - `validator.py`: `validate_mesh` (watertightness, manifoldness, positive volume checks)
  - `exporters.py`: `export_3mf`, `export_stl`, `export_step`
- **`sketch_ingest/`** — Deterministic OpenCV + Tesseract paper-sketch pipeline:
  - `contracts.py`: typed dataclasses (`RawSketchImage`, `VectorLine`, `VectorCircle`, `VectorArc`, `VectorSpline`, `DimensionCallout`, `DimensionBinding`, `VectorizationConfig`, `IngestResult`)
  - `preprocess.py`: page-quad perspective deskew, illumination normalization, blue/ruled notebook line suppression, pen-gap bridging (disc closing, escalating to H/V line closings for end-to-end stroke gaps; outline floor `MIN_OUTER_CAVITY_FRAC`), structural vs. text/dimension-bar separation, multi-stroke hole coalescing
  - `vectorizer.py`: jitter-smoothed corner/curvature splitting, line/circle/arc/spline fitting (`fit_circle_kasa`, `fit_circle_taubin`), orthogonal & collinear cleanup, leader-tick pruning, `HoughCircles` fallback, and interactive shape conversion (`convert_selected_primitives`)
  - `label_ocr.py`: GUI-free label reading: text ink = binary ink minus geometry and long straight strokes (any angle; line-cut glyphs healed), label blobs (writing-line split), orientation candidates (level / baseline / principal axis, 90° for vertical text), crop variants (mask / Otsu / adaptive, upscaled to ~56 px glyphs), glyph-shape digit check (two stacked loops = 8, thin loop-less glyph = 1), and `TesseractBatchRunner` (all crops in one Tesseract launch per `--psm` config, configs in parallel)
  - `ocr_dimensions.py`: dimension parsing (`split_label_text` / `parse_dimension_text`: number vs. unit / DIA / Ø / R, letter→digit fixes only inside the number, merged digit gaps), read consolidation per label, placement-driven binding (`bind_labels`: beside a vertical edge = vertical distance, under / over a horizontal edge = horizontal distance, DIA near a circle = diameter, inherited by similar unlabeled holes), `sanity_check_callouts` (reads vs. drawn proportions and vs. similar holes → `check_value` + `suggested_value`), outlier-filtered calibration
  - `editing.py`: GUI-free review-dialog editing helpers: px↔mm mapping (`PxMmMapper`), draw-tool shape builders (line / rectangle / circle / 3-point arc / slot), `delete_primitives`, per-hole `convert_selection_grouped`, and the deep-copy snapshot `EditHistory` (undo/redo, 100 steps; `UndoHistory[EditSnapshot]`). Snapping / preview / H/V helpers are re-exported from `cad_core/sketch/draw_tools.py`.
  - `pipeline.py`: `SketchIngestPipeline`, `SketchToCadBinder` (proportional X/Y pre-scaling, `(0,0)` origin normalization, interior hole clearance guard, named parameters, divergence fallback), `ingest_to_part_document`
  - `vlm_harness.py` + `sketch_reader.py`: local-model drawing reader (two short questions per view; outline, holes and width / height are checked against the ink), `bar_reader.py` (long notched parts whose sizes must add up), `corner_reader.py` (desk tops that wrap a corner: a cut list of mitered boards), `blueprint.py` (`DrawingBlueprint`, view reconciliation, checks), `design_variants.py` (V1 to V4), `studio_render.py` (SVG)
  - `local_ai/`: GUI-free managed local-only VLM engine (`catalog.py`, `hardware.py`, `downloader.py`, `runtime.py`, `settings.py`) — Windows Vulkan/CPU `llama-server` + quantized `Qwen3-VL` GGUFs strictly on `127.0.0.1` loopback, SHA-256-verified resumable downloads, persistent `QSettings` opt-in with AI Disclosure & Accuracy Warning
- **`ui_desktop/`** — Qt 6 desktop GUI:
  - `app.py`, `main_window.py` (`CadMainWindow`: sketch mode state machine, Sketch menu/toolbars, document undo/redo), `viewport.py`, `feature_tree.py`, `inspector.py`
  - `sketch_mode.py`: sketch-mode presentation only (`SketchOverlay` VTK actors on an overlay renderer layer, `SketchPanel` with the "DOF remaining" readout and dimension table)
  - `solid_panel.py` (Phase 3B): the Extrude / Revolve Feature panel (typed values, live preview, depth arrow wiring lives in `main_window.py` / `viewport.py`)
  - `drawing_studio_dialog.py`, `local_ai_settings_dialog.py`, `worker_utils.py`: Base Drawing Studio, AI settings and downloads, safe background-thread shutdown
  - `sketch_import_dialog.py`: background `QThread` import & review dialog with ~14 px picking, hover/selection halos, left-drag rubber-band box selection, Shapes conversion toolbar, Draw toolbar (Select / Line / Rectangle / Circle / Arc / Slot), Undo / Redo (`Ctrl+Z`, `Ctrl+Y` / `Ctrl+Shift+Z`), Delete Selected, and batch hole/dimension assignment; editing logic lives in `sketch_ingest/editing.py`
- **`tests/`** & **`tests/fixtures/`** — `pytest` suite (`test_units.py`, `test_sketch_solver.py`, `test_modeling.py`, `test_print_export.py`, `test_sketch_ingest.py`, `test_sketch_editing.py`, `test_ui_smoke.py`, `test_sketch_mode_core.py`, `test_ui_sketch_mode.py`, Phase 3B: `test_solid_ops.py`, `test_face_refs.py`, `test_rebuild_3b.py`, `test_feature_edit.py`, `test_ui_solids.py`, `test_solids_integration.py`).

## 4. Mandatory Verification
- Always run the full test suite after making changes:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
  - **Docs-only commits** (only `*.md` files changed) may skip the full pytest run.
- Line endings: `.gitattributes` pins `*.py` / `*.md` to LF (the repository stores LF); keep new files LF.
- Test photos must not carry EXIF/GPS metadata: strip it (pixel data unchanged) before adding any image to the repo. The repo is **public** and phone photos carry GPS.
  - Commit JPEG only. Don't add HEIC/AVIF/other phone exports: they carry EXIF too and the venv can't strip them (a HEIC and an AVIF with GPS had to be purged from history).
  - Keep only the `Orientation` tag if the photo needs it to display upright; drop everything else.
  - Verify by parsing the EXIF (e.g. Pillow `getexif()` / GPS IFD `0x8825`), not by eye; check every image being added.
- Git history: never rewrite history or force-push without the owner's explicit OK. `main` was rewritten once (2026-12-05, GPS purge); see HANDOFF.md.
- Maintain comments/docstrings on untouched code and never disable or weaken failing assertions.
