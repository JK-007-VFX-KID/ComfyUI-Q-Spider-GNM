"""Blender importer for ComfyUI-GNM-Prediction v3 PRO (openxr68.json).

Usage in Blender Scripting workspace:
1. Select your rigged/shape-keyed head mesh (with matching OpenXR 68 shape key names).
2. Set JSON_PATH below and run the script.
"""

import json
import bpy  # type: ignore

JSON_PATH = r"C:\path\to\openxr68.json"
FRAME_OFFSET = 1


def import_openxr_to_active_mesh(json_path: str, frame_offset: int = 1) -> None:
    obj = bpy.context.active_object
    if obj is None or obj.data.shape_keys is None:
        raise RuntimeError("Select a mesh object that has Shape Keys matching OpenXR 68 names.")

    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    keys = obj.data.shape_keys.key_blocks
    for frame_data in data["frames"]:
        f = int(frame_data["frame"]) + frame_offset
        for name, weight in frame_data["blendshapes"].items():
            if name in keys:
                keys[name].value = float(weight)
                keys[name].keyframe_insert(data_path="value", frame=f)

    print(f"[GNM-PRO] Imported {len(data['frames'])} frames onto '{obj.name}'.")


if __name__ == "__main__":
    import_openxr_to_active_mesh(JSON_PATH, FRAME_OFFSET)
