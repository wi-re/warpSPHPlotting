# Verification notes and reproducible evidence

This directory contains written findings, measured summaries and limitations.
Generated screenshots, videos, simulation states/checkpoints, profiles, raw
measurements, package builds and run logs are excluded from Git.

The original evidence was moved with SHA-256 verification to the sibling
`../warpSPHDevelopment/plotting/` directory. Its `reports/` and `output/` trees
retain the original relative paths; `manifests/migration-2026-10-16.json` records
the migration. This development archive is managed and backed up separately.

Examples and the review notebook now default to that external project directory.
Set `WARPSPH_DEVELOPMENT_ROOT` to relocate the shared archive; tools append
`plotting` themselves. Resolving a path does not create directories or run a
simulation. Required `--input`/`--output` flags continue to accept explicit paths.
Historical figure and raw-data references below are archive-relative filenames,
not missing files to download from this repository.

## Reproduce

Install the plotting dependencies from the repository root. Real trajectories
also require the optional sibling warpSPH frontend and its bootstrap environment.
Without recordings, the interactive notebook offers an explicitly labeled
analytical Taylor–Green fallback. To regenerate the four recordings used by
the replay checks, point the tools at a fresh development root:

```bash
export WARPSPH_DEVELOPMENT_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/warpsph-recordings.XXXXXXXX")"
pip install -e '.[dev,plot-all]'
python examples/regenerate_frontends.py --dry-run
python examples/regenerate_frontends.py
```

The regeneration script records the case resolutions, step counts and snapshot
intervals used in the long-run reports. These coarse simulations check plotting;
they do not establish physical convergence or experimental agreement. Regenerated
outputs on another revision/runtime are new evidence, not byte-identical archival
results. Keep significant historical runs under distinct output directories.

Renderer-only examples and regressions need no saved frontend data:

```bash
export MPLBACKEND=Agg EGL_PLATFORM=surfaceless PYVISTA_OFF_SCREEN=true
export VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow
evidence="${WARPSPH_DEVELOPMENT_ROOT:-$PWD/../warpSPHDevelopment}/plotting/reports"
mkdir -p "$evidence"
run="$(mktemp -d "$evidence/render.XXXXXXXX")"
python examples/quickstart.py --backend matplotlib --output "$run/quickstart"
python examples/colorbar_layout.py --backend pyvista --output "$run/colorbar.png"
python examples/three_dimensions.py --backend pyvista --output "$run/3d"
python -m pytest -q -rs tests
```

The offscreen settings match [CI](../.github/workflows/tests.yml) and require a
working EGL driver for PyVista and Vispy. After generating or restoring the
recordings, use fresh output paths within the development archive:

```bash
evidence="${WARPSPH_DEVELOPMENT_ROOT:-$PWD/../warpSPHDevelopment}/plotting/reports"
run="$(mktemp -d "$evidence/replay.XXXXXXXX")"
python examples/verify_viewport.py --output "$run/viewport"
python examples/verify_marrone_sizing.py --output "$run/marrone-sizing"
python examples/verify_vispy_notebook.py --output "$run/vispy-notebook"
python examples/verify_notebook_camera.py --with-vispy --output "$run/notebook-camera"
python examples/verify_sizing_preparation.py --output "$run/sizing-preparation"
```

Notebook renderers need their widget/trame dependencies and a working graphics
context. Native GLFW tests explicitly skip when no display is available. Use
`EGL_PLATFORM=surfaceless` for headless Vispy image-mode examples. Tests construct
their own small inputs and do not depend on the external archive. The retained
`examples/_reference_sizing.py` is the small historical estimator needed to
reproduce the documented before/after preparation comparison.

## Migration verification

The archive migration preserves 1,522 files (107,619,747 bytes), including the
original executed notebooks. Generated files were removed only after source and
destination hashes matched. The source checkout retains notebook code and prose,
with embedded outputs cleared. Only Markdown reports are tracked here; generated
output paths are ignored.

After relocation, the full suite passes **132 tests on NVIDIA** and **130 with
two explicit display-dependent skips in the CPU sandbox**. The notebook discovers
all four archived recordings; the replay check completes 18 retained-camera
updates and 12 requested refits using the relocated data. Fresh logs and renders
are in the separate archive's `reports/archive-migration/` directory.
