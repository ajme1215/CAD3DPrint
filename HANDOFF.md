# CAD3DPrint — Session Handoff (start here)

A standalone, deterministic Windows parametric CAD app for 3D printing: Python 3.12, OpenCascade (OCP) B-Rep kernel,
SciPy 2D constraint solver, PySide6 (Qt 6) + VTK desktop GUI, and an OpenCV + Tesseract paper-sketch importer.
**Zero AI / ML anywhere.** Standing rules are in `GEMINI.md` (summarized in `CLAUDE.md`); this file is the current
state, the code map, known issues and the roadmap.

## 0. Cold-start checklist
1. Read `GEMINI.md` (hard rules) and this file.
2. Run the suite and confirm the baseline: `.\.venv\Scripts\python.exe -m pytest -v` → **`93 passed`**.
3. Next work item: **Phase 3A.5 — pro sketching UX** (§6). Propose a design to the owner before building, and
   **never commit or push without the owner's approval.**

## 1. Current Status
- **Workspace:** `C:\Projects\CAD3DPrint` · **Remote:** `https://github.com/ajme1215/CAD3DPrint.git` (public) · branch `main`.
- **Phases done:** Phase 1 (core CAD engine, viewer, print export), Phase 2 (paper-sketch ingestion + review dialog),
  **Phase 3A (interactive 2D sketching in the main window) — done and committed.**
- **Tests:** **`93 passed`** (65 before Phase 3A; +24 GUI-free sketch-mode tests, +4 offscreen UI sketch-mode tests).
  Usually ~15–18 s with real Tesseract OCR (see §5 item 4 for occasional slow runs).
- **Git history:** `dc863d0` initial, `3ff9b63` Phase 1, `b0aea56` / `590cc26` Phase 2 checkpoints, `621799d` Phase 2
  milestone, `ff193ab` docs, then the Phase 3A commit (see `git log`). History was rewritten once on 2026-12-05 to purge
  GPS photos (§5 item 3): the old ids `64cdc25` / `3c34dfa` / `40981d2` no longer exist, so any clone made before that
  must be re-cloned (or `git fetch` + `git reset --hard origin/main`).

## 2. How to Run
All commands from `C:\Projects\CAD3DPrint` in PowerShell, always with the venv interpreter:
```powershell
.\.venv\Scripts\python.exe -m ui_desktop.app        # desktop app
.\.venv\Scripts\python.exe -m pytest -v             # full suite (must pass before any commit)
.\.venv\Scripts\python.exe -m pytest tests\test_sketch_mode_core.py -v   # one file
```
- UI tests run offscreen (`QT_QPA_PLATFORM=offscreen` is set by the tests); no display needed.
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
    - `sketch/tool_state.py` — `SketchToolState`: Select / Draw / Dimension state machine and snap resolution.
  - `tessellation.py` (B-Rep → mesh), `sample_parts.py` (built-in mounting bracket).
- **`print_export/`** — `validation.py` (watertight / manifold / volume checks), `exporters.py` (`.3mf`, `.stl`, `.step`).
- **`sketch_ingest/`** — Phase 2 paper-sketch pipeline: `contracts.py` (dataclasses), `preprocess.py`, `vectorizer.py`,
  `ocr_dimensions.py`, `pipeline.py` (`SketchIngestPipeline`, `SketchToCadBinder`), `editing.py` (review-dialog editing
  helpers, `EditHistory`).
- **`ui_desktop/`** — Qt 6 GUI:
  - `app.py` (entry point), `main_window.py` (`CadMainWindow`: menus / toolbars, sketch-mode state machine
    `idle` / `pick_face` / `editing`, document undo / redo), `viewport.py` (VTK viewport, picking, sketch input hooks,
    overlay renderer layer), `feature_tree.py`, `inspector.py`.
  - `sketch_mode.py` — `SketchOverlay` (VTK actors for grid / geometry / preview / labels) and `SketchPanel`
    (DOF readout, dimension table, Finish / Cancel).
  - `sketch_import_dialog.py` — Phase 2 import & review dialog.
- **`tests/`** — `test_units`, `test_sketch_solver`, `test_modeling`, `test_print_export`, `test_sketch_ingest`,
  `test_sketch_editing`, `test_ui_smoke`, `test_sketch_mode_core` (GUI-free 3A), `test_ui_sketch_mode` (offscreen 3A);
  photos in `tests/fixtures/`.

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
  - **Scaling note:** hand-drawn proportions are rarely exact (IMG_5992 is drawn at aspect ~1.73, not 80/50 = 1.6). Assigning only the 80 mm width scales uniformly (→ ~80 × 46). **Assign both 80 and 50** (and the hole diameters) for an exact 80 × 50 plate with 10 mm holes; the binder scales X and Y independently.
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

---

## 5. Open Issues & Known Limitations
1. ~~Fix dropped outer border on `IMG_5992.jpg`~~ — **Done** (Phase 2). The frame is three pen strokes whose tapered tips meet end-to-end (~7 px gap); fixed with H/V line closings. Regression tests: `test_img_5992_*` in `tests/test_sketch_ingest.py`, plus `tests/test_ui_smoke.py`.
2. ~~Draw-on-Canvas tools + Undo/Redo in the import dialog~~ — **Done** (Phase 2).
3. ~~Privacy: GPS photos in a public repo~~ — **Done, with owner follow-ups.**
   - EXIF/GPS stripped from `IMG_5991.jpg`, `IMG_5992.jpg`, `tests/fixtures/sample_hand_sketch.jpg` and `IMG_5988.jpeg` (Orientation kept). `IMG_5992.HEIC` / `.avif` (GPS duplicates) removed.
   - History purged with `git filter-repo` over `3ff9b63..main` only (`dc863d0` and `3ff9b63` keep their ids), then force-pushed (`64cdc25` → `621799d`). An exhaustive scan of every blob found only 3 image blobs, none with GPS.
   - **Owner follow-ups:** (a) ask GitHub Support to purge cached views of the old commits `64cdc25` / `3c34dfa` / `40981d2`; (b) clones/forks made before the purge still hold the GPS photos, so treat that location as exposed; (c) local backups `C:\Projects\CAD3DPrint-backup.git` and `C:\Projects\CAD3DPrint-pre-purge.bundle` still contain the originals: keep private, delete when no longer needed.
4. **Test runtime:** usually ~15–18 s, but two runs on 2026-12-05 took ~3.5 min with no code change (likely machine load / Tesseract). Not investigated.
5. **Known issue — holes very close to the border (sketch import):** holes are searched inside the outline eroded by 11 px (`inner_zone` in `_separate_structural_and_text`, `preprocess.py`). A hole whose edge is within ~5 px of the border's inner edge gets clipped open and can be lost or merged into the wall. Not fixed; needs a different inner-zone strategy (e.g. wall-aware masking instead of a uniform erosion).
6. **Known issue — OCR on IMG_5992:** Tesseract misreads its handwriting (e.g. `7`, and `GS 5 50 O Q` → 5.0), flagged `needs_review`; enter dimensions manually.
7. **Line endings:** `.gitattributes` pins `*.py` / `*.md` to LF; keep new files LF.
8. **Known issue (revisit in 3B) — face sketches keep a fixed plane copy:** "Sketch on Face" stores a copy of the face's plane (origin / normal / X axis) in the `SketchFeature`; there is **no link back to the face**. If upstream features change (e.g. the base plate gets thicker), the sketch stays where it was and does not follow the face. Needs persistent face references (topological naming) or re-deriving the plane from a referenced feature + face selector at rebuild.
9. **Phase 3A limitations (targets for 3A.5):** Dimension tool covers length / diameter / radius / point-to-point distance only (no angle, no point-to-line distance); no trim / extend / sketch fillet / construction toggle; geometry can't be dragged; values can't be typed while drawing; dimension values are edited in the panel table (no in-canvas editing) and entered through a modal `QInputDialog`; while editing an existing sketch the full current model is shown (not rolled back to before the sketch). The plane grid is hard to see through a solid whose face lies exactly on the sketch plane (the sketch itself is always visible via the overlay layer).

---

## 6. Roadmap
- **Phase 1, Phase 2, Phase 3A — Done.**
- **NEXT — Phase 3A.5: "pro sketching UX"** (keep logic in the GUI-free `cad_core/sketch/` modules with unit tests; the Qt side stays thin):
  - **Inference snaps:** midpoint, center, quadrant, on-curve, intersection, and dashed H/V / extension alignment to existing points, with the matching constraint added on snap.
  - **Typed values while drawing:** type length / angle / diameter / width during a draw step (Tab between fields); typed values become dimensions.
  - **Drag-solve:** drag points / entities with live re-solve; fully constrained geometry stays put.
  - **More tools:** e.g. polyline / chained lines, center rectangle, center-point and tangent arcs, trim / extend, sketch fillet, construction toggle, mirror.
  - **More constraints / dimensions:** e.g. manual coincident / parallel / perpendicular / tangent / equal / symmetric / fix, angle and point-to-line dimensions, in-canvas dimension editing.
  - Also consider §5 item 9 (non-modal value entry, rolling the model back while editing an older sketch).
- **Phase 3B — solids:** interactive 3D feature authoring from sketches / picked faces and edges: **Extrude Boss / Cut**, **Hole**, **Fillet**, **Chamfer**, **Boolean Combine / Cut**, **Mirror / Pattern** (Extrude from a finished sketch is the natural first step: sketches already rebuild into faces). Fix §5 item 8 (face sketches following their face).
- **Phase 3C — print tools:** 3D-printing–oriented tooling on top of `print_export/` (scope to be agreed with the owner).
- **Phase 3D — polish:** overall UX / visual polish and robustness (scope to be agreed with the owner).
