<div align="center">
  <img src="web/assets/banner.jpeg" alt="Q-Spider GNM Banner" width="100%" />
  <br /><br />
  <img src="web/assets/q_spider_logo.png" alt="Q-Spider GNM Logo" width="110" />
  <h1>Q-Spider GNM (ComfyUI)</h1>
  <p><strong>Studio-ready facial performance capture for VFX — powered by <a href="https://github.com/google/GNM">Google GNM</a> (Apache 2.0).</strong></p>
  <p>EXR / Video → Facial Track & Solve Vault (<code>.qsp</code>) → Interactive 3D Orbit Viewport → Versioned Exports for <strong>Nuke, Blender, Maya & Unreal Engine</strong>.</p>
</div>

## Workflow Overview
<img src="web/assets/workflow_graph.png" alt="Q-Spider GNM ComfyUI Workflow" width="100%" />

## Features in v0.1 (First Public Release)
- **Solve Vault (`3b. Solve Vault`)**: Saves solved `gnm_sequence` tracks directly inside your shot folder (`<shot_root>/<shot_name>/vault/<shot_name>_<version_tag>.qsp`) with a pulsing **Q-Spider logo status badge**, live dropdown version picker, and **`+ Minor` / `+ Major`** buttons. Reload old solves in **~0.2 seconds** instead of re-tracking.
- **Real Interactive 3D Orbit Viewport (`4b. Expression Editor & Finder`)**: HTML5 `<canvas>` 3D renderer with **natural orbit drag**, zoom, **Solid / Wire** toggle, and semantic coloring (studio blue skin, off-white sclera, ice-blue iris, dark limbal ring, black pupil, ivory teeth, coral tongue).
- **68-Channel OpenXR Expression Editor**: Live draggable sliders (`0.00×`–`3.00×`), live effective peak readout, **per-row `↺` reset**, region filters, and peak-frame jump. *(Note: sliders drive the exact exported OpenXR 68 curves; 3D viewport flex is an approximate live preview because Google's GNM forward model doesn't ship an OpenXR→vertex inverse rig.)*
- **Studio-Grade Versioned Export (`5. Export Shot Folders`)**: Built-in **`+ Minor` / `+ Major`** version-up (`v001_001 → v001_002 → v002_001`), full-resolution EXRs, semantic `part_id`, **32-bit UV/STMap & Z-Depth**, Nuke-safe OBJ (`vn`/`vt`/`g`), and **single-file binary `.pc2` + `load_in_blender.py`** for Blender.
- **Hero Actor Identity Lock (`.gnm_id`)**: Optional in Node 4 (`save_from_shot` / `load_and_lock`) to lock an actor's skull proportions across multiple shots while keeping each shot's performance.
- **Built-in QC Tools**: Interactive **`Video Comparer`** (wipe slider + 3-up view), **`Video Preview`**, and **`Export Summary`**.

## Downloads & Requirements
- **Upstream Model / Code**: [Google GNM (`google/GNM`, Apache 2.0)](https://github.com/google/GNM)
- **Models auto-download** on first Run when Node 1 `remote_source = HTTP` (stored under `ComfyUI/models/gnm/` or your custom `cache_dir`).
- **Python dependencies**:
```bash
pip install -r requirements.txt
pip install google-gnm jax jaxlib chex optax toolz
```
*(Optional for OpenEXR if OpenCV lacks EXR support: `pip install OpenEXR Imath`.)*

## Install (Keep Single Folder Depth!)
1. Copy `ComfyUI-Q-Spider-GNM/` into your `ComfyUI/custom_nodes/` folder so the path is **one folder deep**:
   ```
   ComfyUI/custom_nodes/ComfyUI-Q-Spider-GNM/__init__.py
   ```
2. Restart ComfyUI and hard-refresh your browser (`Ctrl+Shift+R`).
3. Drag and drop **`workflows/Q-Spider-GNM-v0.1-Studio-Workflow.json`** onto the ComfyUI canvas — it includes color-coded backdrops, download links, save paths, and DCC import notes.

## Output Folder Structure
Every export lands cleanly inside your chosen `<shot_root_dir>/<shot_name>/`:
```
<shot_root_dir>/<shot_name>/
├── vault/
│   └── <shot_name>_v001_001.qsp     # Permanent solved track (Node 3b)
└── v001_001/                        # Versioned export (Node 5)
    ├── plates/                      # Input RGB frames
    ├── preview/                     # H.264 QC previews
    ├── passes/
    │   ├── normals/                 # 32-bit EXR normals
    │   ├── mask/                    # Feathered alpha matte
    │   ├── part_id/                 # Semantic Part-ID matte
    │   ├── uv_stmap/                # 32-bit float UV / STMap EXR
    │   └── depth/                   # 32-bit metric Z-Depth EXR
    ├── geo/                         # OBJ (vn/vt/g) + .pc2 + load_in_blender.py
    ├── animation/                   # openxr68.csv & openxr68.json
    └── camera/                      # crop_transform.json
```

## Importing Into DCCs
- **Blender**: Run `<version>/geo/load_in_blender.py` in Blender's Scripting tab to load a single animated head via the binary **`.pc2` Mesh Cache** modifier. Use `dcc_importers/blender_import_openxr68.py` for OpenXR 68 blendshapes.
- **Foundry Nuke 17**: Read `normals`, `mask`, `part_id`, `uv_stmap`, and `depth` directly. OBJs include `vn`, locked `vt`, and named `g` groups for clean `ReadGeo` import.
- **Maya / Unreal Engine**: Import `animation/openxr68.csv` or `.json` using `dcc_importers/maya_import_openxr68.py` or Unreal Sequencer / MetaHuman tools.

## Upgrading Safely
When updating this node pack later, **overwrite** the folder without deleting `.gnm_cache/`, `.gnm_identities/`, or your shot `vault/` folders.

## Credits & License
- Built on **[Google GNM](https://github.com/google/GNM)** (Apache License 2.0).
- All Q-Spider GNM custom ComfyUI nodes, UI extensions, and studio pipeline tools are released for the VFX community.
