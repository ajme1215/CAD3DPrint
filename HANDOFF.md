# CAD3DPrint — Session Handoff & Next Tasks

## 1. Repository & Test Checkpoint
- **Workspace:** `C:\Projects\CAD3DPrint`
- **GitHub Remote:** `https://github.com/ajme1215/CAD3DPrint.git`
- **Git State:** Phase 1 committed on `main` (`3ff9b63`); Phase 2 deterministic ingestion, overhaul, and Shape Conversion Toolbar changes are in the local working tree.
- **Test Status:** **`34 passed in 15.53s`** (`.\.venv\Scripts\python.exe -m pytest -v` with real Tesseract OCR).

## 2. What Is Working (Phase 1 & Phase 2 Complete)
### Phase 1 — Core CAD Engine, Desktop Viewer & Print Export
- Parametric `PartDocument` (`SketchFeature`, `ExtrudeFeature`, `RevolveFeature`, `FilletFeature`, `ChamferFeature`, `BooleanFeature`) with JSON save/load.
- Bounded 2D constraint solver (`max_nfev` caps, active-variable pruning, clean divergence fallback).
- OpenCascade B-Rep rebuilds, adaptive tessellation, watertight manifold mesh validation, and `.3mf` / `.stl` / `.step` export.
- `CadMainWindow` (PySide6 + VTK viewport, feature tree, property inspector, `mm` ↔ `in` unit toggle).

### Phase 2 — Deterministic Paper Sketch Ingestion & Interactive Review (`sketch_ingest/` & `ui_desktop/sketch_import_dialog.py`)
- **Preprocessing (`preprocess.py`):** Page-quad perspective deskew, BGR illumination normalization, blue/colored & thin horizontal ruled-line suppression, pen-lift gap outer-cavity bridging, external open dimension-bar filtering, and multi-stroke broken hole coalescing.
- **Vectorization (`vectorizer.py`):** Circular jitter smoothing before split detection, collinear & post-snap corner-bevel merging, default `8°` orthogonal H/V/90° snapping, leader-tick pruning, circularity + `cv2.fitEllipse` + Kasa/Taubin circle fits + `cv2.HoughCircles` fallback (`IMG_5991.jpg` / `tests/fixtures/sample_hand_sketch.jpg` cleans to `4` outer lines and `4` hole circles).
- **Scale & Dimension Binding (`pipeline.py`, `ocr_dimensions.py`):** Local Tesseract OCR with hand-print normalizations (`I0`/`l0`→`10`, `2O`→`20`, `DIA`/`MM`) flagged `needs_review=True` when uncertain; `SketchToCadBinder` performs proportional X/Y pre-scaling, `(0,0)` origin normalization, interior hole wall-clearance clamping, and assigns editable semantic parameter names (`width`, `height`, `hole_1_dia`..).
- **Sketch Import & Review Dialog (`sketch_import_dialog.py`):**
  - Runs OpenCV + Tesseract analysis and 3D B-Rep rebuilds off the UI thread (`QThread`).
  - Supports forgiving ~14 px picking, hover/selected glow halos, `Ctrl/Shift+Click` toggle, **Select All Holes**, left-drag rubber-band box selection (`Shift+Drag` additive), batch dimension assignment, and the **Shapes (Convert Selection)** toolbar (`Line`, `Circle`, `Arc`, `Rectangle`, `Slot`, `Spline`) backed by `convert_selected_primitives`.

---

## 3. Open Issues & Immediate Next Tasks
1. **Fix Dropped Outer Rectangular Border on `IMG_5992.jpg` (`Lines: 0, Circles: 4`):**
   - **Symptom:** Running the current pipeline on `C:\Projects\CAD3DPrint\IMG_5992.jpg` detects the 4 interior circles (`Circles: 4`) cleanly, but drops the outer rectangular border (`Lines: 0`).
   - **Where to look:** `sketch_ingest/preprocess.py` (`_extract_outer_cavity_for_hand_sketch`, `_separate_structural_and_text`, `_normalize_illumination_and_binarize`) and `sketch_ingest/vectorizer.py` (`_extract_closed_loops_px`).
   - **Action:** Diagnose why the outer frame in `IMG_5992.jpg` fails outer cavity / structural loop extraction (e.g., thin or lightly contrasted outer edges, larger pen-lift corner gaps, page border crop, or silhouette/area filtering), fix deterministically without regressing `sample_hand_sketch.jpg` (`IMG_5991.jpg`) or synthetic tests, copy `IMG_5992.jpg` into `tests/fixtures/`, and add a regression test in `tests/test_sketch_ingest.py`.

2. **Add Draw-on-Canvas Shape Tools + Undo/Redo (`Ctrl+Z` / `Ctrl+Y`) in `SketchImportDialog`:**
   - Allow users to switch into interactive canvas draw tools (e.g., Draw **Line**, **Circle**, **Rectangle**, **Slot**, **Arc**) directly over the cleaned sketch image overlay inside `_ZoomableSketchView` when part of a drawing is too faint or missing.
   - Add a deterministic Undo/Redo snapshot stack (`Ctrl+Z` / `Ctrl+Y` shortcuts + Undo/Redo toolbar buttons) covering drawn shapes, **Shapes** conversions, and dimension table edits/assignments.

3. **Commit Phase 2 Milestone to Git (`main`):**
   - Once `IMG_5992.jpg` border detection, Draw-on-Canvas tools, and Undo/Redo are tested green (`pytest -v`), stage and commit Phase 2 cleanly to `main`.

---

## 4. Phase 3 Roadmap (Next Milestone After Phase 2 Polish)
- **Interactive 2D Sketching & Direct 3D Feature Modeling inside `CadMainWindow`:**
  - In-viewport / interactive 2D sketch creation & editing tools on named datum planes or existing planar B-Rep faces (**Sketch on Face / Plane**).
  - Direct 3D feature authoring dialogs and VTK face/edge interactive selection for **Extrude Boss / Cut**, **Hole**, **Fillet**, **Chamfer**, **Boolean Combine/Cut**, and **Mirror / Pattern**.
