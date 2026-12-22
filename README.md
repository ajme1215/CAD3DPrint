# CAD3DPrint

Standalone Windows desktop parametric CAD application for 3D printing. The modeling and export stack (`cad_core/`, `print_export/`) is deterministic. AI assistance is optional and **runs only on your own computer** (`127.0.0.1`): photos, drawings and parts are never sent to the cloud. Today it reads paper sketches; the CAD section may use it later.

## Architecture

The repository is cleanly decoupled into four modules:

1. **`cad_core/`** — Parametric 2D/3D B-Rep geometry kernel backed by OpenCascade Technology 7.9.3 (`cadquery-ocp`), a deterministic 2D geometric/dimensional constraint solver (`scipy.optimize.least_squares` + SVD Jacobian DOF analysis), strict unit tracking (`mm` canonical, exact `25.4 mm/in` conversion), and a parametric feature history engine (`Sketch`, `Extrude`, `Cut`, `Revolve`, `Fillet`, `Chamfer`, `Boolean`). Zero UI imports.
2. **`print_export/`** — Mesh tessellation validation (watertightness, manifoldness, winding consistency, signed volume, degeneracy, shell count) and export to `.3mf` (3MF Core Spec v1.3.0 with `unit="millimeter"` and Bambu Studio object metadata), binary/ASCII `.stl`, and `.step` (AP214/AP242).
3. **`ui_desktop/`** — Native Windows Qt 6 (`PySide6`) desktop application with hardware-accelerated OpenGL 3D viewport (`VTK 9.6` via `QVTKRenderWindowInteractor`), orbit/pan/zoom, analytical B-Rep face/edge picking & highlighting, feature history tree, and unit-aware property/dimension inspector.
4. **`sketch_ingest/`** — Paper-sketch ingestion with both the deterministic OpenCV + Tesseract fallback (`opencv-python` perspective deskew, illumination normalization, curve-preserving circle/arc/line/spline extraction, batched local Tesseract OCR) and the managed, opt-in local-only VLM engine (`sketch_ingest/local_ai/`, standalone `llama-server` Vulkan/CPU + quantized `Qwen3-VL` GGUF over `127.0.0.1` loopback only — never uploads photos online).

## Exact Dependencies

- `cadquery-ocp==7.9.3.1.1` (OpenCascade Technology 7.9.3 C++ B-Rep kernel)
- `vtk==9.6.2` (OpenGL 3D viewport + Qt6 widget integration)
- `PySide6>=6.8,<6.13` (Native Windows Qt 6 UI)
- `numpy>=2.0,<3.0` (Geometry & mesh arrays)
- `scipy>=1.14,<2.0` (Deterministic 2D constraint solver)
- `opencv-python>=4.10,<6.0` (Deterministic paper-sketch image processing)
- `pytesseract>=0.3.13` (Local Tesseract OCR wrapper; requires local Tesseract binary via `scoop install tesseract` or `winget install -e --id UB-Mannheim.TesseractOCR`)
- `pytest>=8.0` (Dev/test suite)

## Setup & Usage (Windows PowerShell)

```powershell
# 1. Create an isolated Python 3.12 virtual environment
cd C:\Projects\CAD3DPrint
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install exact deterministic dependencies and editable package
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 3. Run the automated verification suite
pytest -v

# 4. Headlessly build the test part, validate watertightness, and export .3mf, .stl, .step
python scripts/generate_test_part.py

# 5. Launch the Windows desktop CAD application
python -m ui_desktop
```
