"""Autodesk Maya importer for ComfyUI-GNM-Prediction v3 PRO (openxr68.csv).

Usage in Maya Script Editor (Python tab):
1. Set CSV_PATH and BLENDSHAPE_NODE below.
2. Run the script to keyframe all matching OpenXR 68 channels.
"""

import csv
import maya.cmds as cmds  # type: ignore

CSV_PATH = r"C:\path\to\openxr68.csv"
BLENDSHAPE_NODE = "head_blendShape"
FRAME_OFFSET = 1001


def import_openxr_csv_maya(csv_path: str, blendshape_node: str, frame_offset: int = 1001) -> None:
    if not cmds.objExists(blendshape_node):
        raise RuntimeError(f"BlendShape node not found: {blendshape_node}")

    existing_attrs = set(cmds.listAttr(f"{blendshape_node}.w", multi=True) or [])
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        skip = {"frame", "time_sec"}
        count = 0
        for row in reader:
            t = int(row["frame"]) + frame_offset
            for col, val in row.items():
                if col in skip or col not in existing_attrs:
                    continue
                cmds.setKeyframe(blendshape_node, attribute=col, value=float(val), time=t)
            count += 1
    print(f"[GNM-PRO] Keyframed {count} frames on '{blendshape_node}'.")


if __name__ == "__main__":
    import_openxr_csv_maya(CSV_PATH, BLENDSHAPE_NODE, FRAME_OFFSET)
