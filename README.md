# CAD3DPrint

Standalone Windows desktop parametric CAD application for 3D printing. The modeling and export stack (`cad_core/`, `print_export/`) is deterministic. AI assistance is optional and **runs only on your own computer** (`127.0.0.1`): photos, drawings and parts are never sent to the cloud. Today it reads paper sketches and turns typed sentences into holes and rounded or slanted edges.

## Architecture

The repository is split into five modules:

1. **`cad_core/`** — Parametric 2D/3D B-Rep geometry kernel backed by OpenCascade Technology 7.9.3 (`cadquery-ocp`), a deterministic 2D geometric/dimensional constraint solver (`scipy.optimize.least_squares` + SVD Jacobian DOF analysis), strict unit tracking (`mm` canonical, exact `25.4 mm/in` conversion), and a parametric feature history engine (sketch, extrude, cut, revolve, hole, fillet, chamfer, shell, mirror, patterns, text, thread, move). Zero UI imports.
2. **`print_export/`** — Mesh tessellation validation (watertightness, manifoldness, winding consistency, signed volume, degeneracy, shell count) and export to `.3mf` (3MF Core Spec v1.3.0 with `unit="millimeter"` and Bambu Studio object metadata), binary/ASCII `.stl`, and `.step` (AP214/AP242).
3. **`ui_desktop/`** — Native Windows Qt 6 (`PySide6`) desktop application with hardware-accelerated OpenGL 3D viewport (`VTK 9.6` via `QVTKRenderWindowInteractor`), orbit/pan/zoom, analytical B-Rep face/edge picking & highlighting, feature history tree, and unit-aware property/dimension inspector.
4. **`sketch_ingest/`** — Paper-sketch ingestion with both the deterministic OpenCV + Tesseract fallback (`opencv-python` perspective deskew, illumination normalization, curve-preserving circle/arc/line/spline extraction, batched local Tesseract OCR) and the managed, opt-in local-only VLM engine (`sketch_ingest/local_ai/`, standalone `llama-server` Vulkan/CPU + quantized `Qwen3-VL` GGUF over `127.0.0.1` loopback only — never uploads photos online).
5. **`assistant/`** — The AI helper line: a typed sentence becomes a checked order for the normal Hole, Fillet or Chamfer tool. The local model only fills in a form; ordinary code checks it and never makes up a size.

## Exact Dependencies

- `cadquery-ocp==7.9.3.1.1` (OpenCascade Technology 7.9.3 C++ B-Rep kernel)
- `vtk==9.6.2` (OpenGL 3D viewport + Qt6 widget integration)
- `PySide6>=6.8,<6.13` (Native Windows Qt 6 UI)
- `numpy>=2.0,<3.0` (Geometry & mesh arrays)
- `scipy>=1.14,<2.0` (Deterministic 2D constraint solver)
- `opencv-python>=4.10,<6.0` (Deterministic paper-sketch image processing)
- `pytesseract>=0.3.13` (Local Tesseract OCR wrapper; requires local Tesseract binary via `scoop install tesseract` or `winget install -e --id UB-Mannheim.TesseractOCR`)
- `pytest>=8.0` (Dev/test suite)

## Setup

The newest work is on the branch `ai-edges`; `main` is older. You need about 3 GB of free disk space, and up to 9 GB more for the local AI. Current status and what is next: `HANDOFF.md`.

### Linux

Tried on an Arch-based system. The package names for the others are from their own lists and were not tried.

1. Install git, [uv](https://docs.astral.sh/uv/) (it brings the right Python) and Tesseract with English:
   - Arch, CachyOS: `sudo pacman -S git uv tesseract tesseract-data-eng`
   - Debian, Ubuntu: `sudo apt install git tesseract-ocr libxcb-cursor0`, and uv as described on its page
   - Fedora: `sudo dnf install git uv tesseract xcb-util-cursor`
2. Get the program and what it needs:
   ```bash
   git clone -b ai-edges https://github.com/ajme1215/CAD3DPrint.git
   cd CAD3DPrint
   uv venv --python 3.12 .venv
   uv pip install --python .venv -e ".[dev]"
   ```
3. Run all tests (about 4 minutes on 16 threads). The last line must say that all passed:
   ```bash
   .venv/bin/python scripts/run_tests.py
   ```
   Install `xvfb` and `xdotool` too (Arch: `xorg-server-xvfb xdotool`). Without them 25 mouse tests are skipped, and the script counts a skipped test as not passed.
4. Start the program:
   ```bash
   .venv/bin/python -m ui_desktop.app
   ```

### Windows (UNTESTED)

**Nobody has tried these steps yet.** Please correct them here when something is different. Use PowerShell.

1. Install git, Python 3.12 and Tesseract, then open a **new** PowerShell window:
   ```powershell
   winget install -e --id Git.Git
   winget install -e --id Python.Python.3.12
   winget install -e --id UB-Mannheim.TesseractOCR
   ```
   The program finds Tesseract in its usual folder by itself. If not, set the variable `TESSERACT_CMD` to the full path of `tesseract.exe`.
2. Get the program and what it needs. If there is an older copy on this computer, use another folder and leave the old one alone:
   ```powershell
   git clone -b ai-edges https://github.com/ajme1215/CAD3DPrint.git
   cd CAD3DPrint
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```
3. Run all tests. **On Windows the last line cannot say that all passed yet:** at least 27 tests are skipped there on purpose, and the script counts them as not passed (`HANDOFF.md` section 5). Look for lines that start with `FAILED` instead. Two tests of handwriting in `test_label_reading.py` may fail with another version of Tesseract:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_tests.py
   ```
4. Start the program:
   ```powershell
   .\.venv\Scripts\python.exe -m ui_desktop.app
   ```
   If it says that a DLL is missing: `winget install -e --id Microsoft.VCRedist.2015+.x64`.

### Local AI (optional, both systems)

The program works without it. The AI runs only on this computer; the internet is used only for the download.

1. In the program: **Edit > Drawing Ingest & Local AI Settings...** (Ctrl+Shift+,).
2. Tick **Enable Local AI Drawing Ingest** and read the warning.
3. Choose the engine: `vulkan` for a graphics card with a current driver, `cpu` for any computer (slow).
4. Choose the model: **Qwen3-VL 8B** (about 6 GB, graphics card with 8 GB or more) or **4B** (about 3 GB, smaller cards or a fast processor).
5. Press **Download / Setup Selected Model**. Each file is checked after the download.
6. For holes and edges from a typed sentence: **Edit > Settings... > Make holes from a typed sentence**.

The files go to `~/.local/share/cad3dprint/local_ai` on Linux and `%LOCALAPPDATA%\CAD3DPrint\local_ai` on Windows.

### Without the window

`python scripts/generate_test_part.py` (with the Python of `.venv`) builds the test part, checks it and writes `.3mf`, `.stl` and `.step` files.
