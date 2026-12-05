# CAD3DPrint — Session Handoff & Next Tasks

## 1. Repository & Test Checkpoint
- **Workspace:** `C:\Projects\CAD3DPrint`
- **GitHub Remote:** `https://github.com/ajme1215/CAD3DPrint.git`
- **Git State:** `main` is in sync with `origin/main`. History: `dc863d0` initial, `3ff9b63` Phase 1, `b0aea56` / `590cc26` Phase 2 checkpoints, `621799d` Phase 2 milestone (IMG_5992 fix, Draw tools, Undo/Redo, privacy + line-ending cleanup), then this docs update. History was rewritten on 2026-12-05 to purge GPS photos (see §3 item 3): the old ids `64cdc25` / `3c34dfa` / `40981d2` no longer exist, so any clone made before that must be re-cloned (or `git fetch` + `git reset --hard origin/main`).
- **Test Status:** **`65 passed`** (`.\.venv\Scripts\python.exe -m pytest -v`, real Tesseract OCR; ~12 s here, slower when Tesseract is slow on this machine).

## 2. What Is Working (Phase 1 & Phase 2 Complete)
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
  - `IMG_5991.jpg` / `tests/fixtures/sample_hand_sketch.jpg` → `4` lines + `4` circles (output identical to before the Phase 2 polish, full precision).
  - `IMG_5992.jpg` / `tests/fixtures/IMG_5992.jpg` → `4` lines (closed axis-aligned rectangle) + `4` corner circles.
- **Scale & Dimension Binding (`pipeline.py`, `ocr_dimensions.py`):** Local Tesseract OCR with hand-print normalizations (`I0`/`l0`→`10`, `2O`→`20`, `DIA`/`MM`) flagged `needs_review=True` when uncertain; `SketchToCadBinder` performs proportional X/Y pre-scaling, `(0,0)` origin normalization, interior hole wall-clearance clamping, and assigns editable semantic parameter names (`width`, `height`, `hole_1_dia`..).
  - **Scaling note:** hand-drawn proportions are rarely exact (IMG_5992 is drawn at aspect ~1.73, not 80/50 = 1.6). Assigning only the 80 mm width scales uniformly (→ ~80 × 46). **Assign both 80 and 50** (and the hole diameters) for an exact 80 × 50 plate with 10 mm holes; the binder scales X and Y independently.
- **Editing helpers (`editing.py`, new, GUI-free, unit tested in `tests/test_sketch_editing.py`):** `PxMmMapper` (image px ↔ sketch mm, Y-up), draw-tool shape builders, endpoint + Shift H/V snapping, rubber-band preview polylines, `delete_primitives`, `plan_conversion_groups` / `convert_selection_grouped` (per-hole conversion, all-or-nothing), and the deep-copy snapshot `EditHistory`.
- **Sketch Import & Review Dialog (`sketch_import_dialog.py`):**
  - Runs OpenCV + Tesseract analysis and 3D B-Rep rebuilds off the UI thread (`QThread`).
  - Supports forgiving ~14 px picking, hover/selected glow halos, `Ctrl/Shift+Click` toggle, **Select All Holes**, left-drag rubber-band box selection (`Shift+Drag` additive), batch dimension assignment, and the **Shapes (Convert Selection)** toolbar (`Line`, `Circle`, `Arc`, `Rectangle`, `Slot`, `Spline`).
  - **Select All Holes → Circle** now converts each separate hole into its own circle (it used to merge all holes into one fitted circle); dimension rows follow each hole. Overlapping fragments of one hole still merge.
  - **Draw toolbar:** `Select`, `Draw Line` (2 clicks), `Rectangle` (2 corners), `Circle` (center + rim), `Arc` (start, end, pass-through point), `Slot` (2 cap centers + side point for width). Dashed live preview; `Shift` = exact H/V for a line / arc chord / slot axis; clicks snap to existing endpoints within the 14 px pick tolerance (yellow marker; snap wins over Shift); `Esc` cancels the shape in progress, a second `Esc` returns to Select (never closes the dialog). Drawn shapes are normal `VectorLine` / `VectorCircle` / `VectorArc` primitives: selectable, dimensionable, and cut in the 3D rebuild.
  - **Undo / Redo:** `Ctrl+Z`, `Ctrl+Y` / `Ctrl+Shift+Z` and toolbar buttons; full deep-copy snapshots of primitives + callouts/bindings + the dimension table, capped at 100 steps. Covers drawing, Shapes conversions, deletions, dimension assignments, table value/unit/kind/target edits, and add/remove dimension rows. A new analysis resets the history; the table→result sync at Generate is not an undo step.
  - **Delete Selected** (button + `Delete` key on the canvas) removes primitives and the dimension rows bound to them.

---

## 3. Open Issues, Known Limitations & Next Tasks
1. ~~Fix dropped outer border on `IMG_5992.jpg`~~ — **Done.**
   - **Observed on the pre-fix checkpoint (`3c34dfa`, now `590cc26` after the history rewrite):** the outer border produced **0 lines**, and the four corner holes broke into fragments (**4 lines + 6 arcs + 2 splines, 0 circles**; the 4 "lines" were hole fragments) — not "0 lines, 4 circles" as previously recorded. Cause: the frame is three pen strokes; two meet end-to-end on the bottom edge with thin tapered tips (~7 px gap) that a disc closing cannot bridge, so the fallback path kept only an open C-shaped stroke.
   - Regression tests in `tests/test_sketch_ingest.py` (`test_img_5992_*`, incl. a ~3%-coverage small-drawing variant) and `tests/test_ui_smoke.py`.
2. ~~Draw-on-Canvas tools + Undo/Redo~~ — **Done** (see §2).
3. ~~Privacy: GPS photos in a public repo~~ — **Done, with follow-ups.**
   - EXIF/GPS stripped from `IMG_5991.jpg`, `IMG_5992.jpg`, `tests/fixtures/sample_hand_sketch.jpg` (pixels unchanged) and `IMG_5988.jpeg` (GPS removed, Orientation 6 kept so it doesn't display sideways). `IMG_5992.HEIC` and `IMG_5992.avif` (duplicates of the jpg; both carried full GPS) were removed.
   - History purged with `git filter-repo` over `3ff9b63..main` only, so `dc863d0` (GitHub-signed) and `3ff9b63` keep their ids. The GPS blobs were swapped for the stripped versions and the HEIC/AVIF dropped from every commit; then force-pushed (`64cdc25` → `621799d`).
   - Verified: an exhaustive scan of every commit and every blob (file signatures, not extensions; JPEG/PNG/GIF/TIFF/WebP/HEIC/AVIF/video/PDF/ZIP) finds only 3 image blobs, all with no GPS. `pytest` 65 passed on the rewritten history.
   - **Owner follow-ups:** (a) ask GitHub Support to purge cached views of the old commits `64cdc25` / `3c34dfa` / `40981d2` and run GC; until then they're reachable by id. (b) Clones/forks made before the purge still hold the GPS photos; treat that location as exposed. (c) Local backups `C:\Projects\CAD3DPrint-backup.git` and `C:\Projects\CAD3DPrint-pre-purge.bundle` still contain the GPS originals: keep them private, delete when no longer needed.
4. **Test runtime:** the suite usually runs in ~15 s, but two runs on 2026-12-05 took ~3.5 min with no code change (likely machine load / Tesseract). Not investigated.
5. **Known issue — holes very close to the border:** holes are searched inside the outline eroded by 11 px (`inner_zone` in `_separate_structural_and_text`). A hole whose edge is within ~5 px of the border's inner edge gets clipped open and can be lost or merged into the wall. Not fixed (needs a different inner-zone strategy, e.g. wall-aware masking instead of a uniform erosion).
6. **Known issue — OCR on IMG_5992:** Tesseract misreads its handwriting (e.g. `7`, and `GS 5 50 O Q` → 5.0), flagged `needs_review`; enter dimensions manually.
7. **Line endings:** `.gitattributes` pins `*.py` / `*.md` to LF (the repository already stored LF; `core.autocrlf=true` checkouts had produced a CRLF/LF mix).

---

## 4. Phase 3 Roadmap (Next Milestone After Phase 2 Polish)
- **Interactive 2D Sketching & Direct 3D Feature Modeling inside `CadMainWindow`:**
  - In-viewport / interactive 2D sketch creation & editing tools on named datum planes or existing planar B-Rep faces (**Sketch on Face / Plane**).
  - Direct 3D feature authoring dialogs and VTK face/edge interactive selection for **Extrude Boss / Cut**, **Hole**, **Fillet**, **Chamfer**, **Boolean Combine/Cut**, and **Mirror / Pattern**.
