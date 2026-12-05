# CAD3DPrint — Standing Project Rules & Architecture

## 1. Strict Zero-AI / Zero-ML Requirement
- This project is a **100% deterministic engineering & CAD application**.
- **NEVER** add AI, neural network, deep learning, machine learning, or external LLM packages anywhere in code or dependencies (e.g., no `torch`, `tensorflow`, `keras`, `onnx`, `openai`, `anthropic`, `transformers`, `langchain`, `llama`, `scikit-learn`/`sklearn`, `xgboost`, `lightgbm`, `jax`, `diffusers`).
- Enforced automatically by `test_zero_ai_dependencies_installed` in `tests/test_ui_smoke.py`.

## 2. Environment & Deterministic Stack (Windows 11, Python 3.12)
- **Python virtualenv:** `.\.venv\Scripts\python.exe`
- **Launch Desktop GUI:** `.\.venv\Scripts\python.exe -m ui_desktop.app`
- **Core dependencies (`pyproject.toml`):**
  - **B-Rep Kernel:** OpenCascade via `cadquery-ocp==7.9.3.1.1`
  - **3D Viewport:** `vtk==9.6.2`
  - **Desktop GUI (Qt 6):** `PySide6` (`PySide6>=6.8,<6.13`; note: use `PySide6`, not `PyQt6`)
  - **Numericals & Geometry:** `numpy`, `scipy`
  - **Image Processing:** `opencv-python` (`cv2`)
  - **OCR:** `pytesseract` + local Tesseract OCR binary (Windows auto-discovery in `sketch_ingest/ocr_dimensions.py`; locally installed at `C:\Users\Aaron\scoop\shims\tesseract.exe` with `eng.traineddata` under `C:\Users\Aaron\scoop\persist\tesseract\tessdata`)
- **Canonical Units:** Internal geometry is strictly millimeters (`mm`) with lossless `mm` ↔ `in` (`25.4`) conversion handled via `cad_core.units`.

## 3. Repository Architecture
- **`cad_core/`** — Parametric B-Rep modeling engine & 2D solver:
  - `units.py`: `Unit`, `Length`, `Angle`, `DocumentUnits`
  - `sketch/`: `entities.py`, `constraints.py`, `solver.py` (SciPy `least_squares` with active-variable pruning & bounded `max_nfev`), `wire_builder.py` (OpenCascade wire/face reconstruction)
  - `modeling/`: `planes.py`, `features.py`, `operations.py`, `document.py` (`PartDocument` feature tree & `.cadproj.json` persistence)
  - `tessellation.py`: adaptive B-Rep-to-triangle-mesh conversion (`tessellate_shape`)
  - `sample_parts.py`: built-in parametric test bracket (`create_mounting_bracket_document`)
- **`print_export/`** — 3D printing validation & exporters:
  - `validation.py`: `validate_mesh` (watertightness, manifoldness, positive volume checks)
  - `exporters.py`: `export_3mf`, `export_stl`, `export_step`
- **`sketch_ingest/`** — Deterministic OpenCV + Tesseract paper-sketch pipeline:
  - `contracts.py`: typed dataclasses (`RawSketchImage`, `VectorLine`, `VectorCircle`, `VectorArc`, `VectorSpline`, `DimensionCallout`, `DimensionBinding`, `VectorizationConfig`, `IngestResult`)
  - `preprocess.py`: page-quad perspective deskew, illumination normalization, blue/ruled notebook line suppression, pen-gap bridging, structural vs. text/dimension-bar separation, multi-stroke hole coalescing
  - `vectorizer.py`: jitter-smoothed corner/curvature splitting, line/circle/arc/spline fitting (`fit_circle_kasa`, `fit_circle_taubin`), orthogonal & collinear cleanup, leader-tick pruning, `HoughCircles` fallback, and interactive shape conversion (`convert_selected_primitives`)
  - `ocr_dimensions.py`: multi-PSM Tesseract OCR (`--psm 7` / `--psm 6`), dimension unit/fraction/hand-print parsing, spatial binding & outlier-filtered calibration
  - `pipeline.py`: `SketchIngestPipeline`, `SketchToCadBinder` (proportional X/Y pre-scaling, `(0,0)` origin normalization, interior hole clearance guard, named parameters, divergence fallback), `ingest_to_part_document`
- **`ui_desktop/`** — Qt 6 desktop GUI:
  - `app.py`, `main_window.py` (`CadMainWindow`), `vtk_viewport.py`, `feature_tree.py`, `inspector.py`
  - `sketch_import_dialog.py`: background `QThread` import & review dialog with ~14 px picking, hover/selection halos, left-drag rubber-band box selection, Shapes conversion toolbar, and batch hole/dimension assignment
- **`tests/`** & **`tests/fixtures/`** — `pytest` suite (`test_units.py`, `test_sketch_solver.py`, `test_modeling.py`, `test_print_export.py`, `test_sketch_ingest.py`, `test_ui_smoke.py`).

## 4. Mandatory Verification
- Always run the full test suite after making changes:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- Maintain comments/docstrings on untouched code and never disable or weaken failing assertions.
