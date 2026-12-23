"""Foundry Nuke 17 helper for ComfyUI-GNM-Prediction v3 PRO.

Creates a `NoOp` controller node holding animated User knobs for all 68 OpenXR
blendshapes + head/eye rotations, plus prints the inverse-crop transform stats.
"""

import csv
import json
import nuke  # type: ignore

CSV_PATH = r"PATH/TO/openxr68.csv"
CROP_JSON_PATH = r"PATH/TO/crop_transform.json"
FRAME_OFFSET = 1001


def create_gnm_controller(csv_path: str, crop_json_path: str = "", frame_offset: int = 1001) -> None:
    node = nuke.createNode("NoOp", inpanel=True)
    node["name"].setValue("GNM_OpenXR68_Ctrl")

    with open(csv_path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError("CSV has no rows.")

    channels = [c for c in rows[0].keys() if c not in ("frame", "time_sec")]
    tab = nuke.Tab_Knob("gnm_tab", "GNM OpenXR 68")
    node.addKnob(tab)

    knobs = {}
    for ch in channels:
        k = nuke.Double_Knob(f"gnm_{ch}", ch)
        k.setAnimated()
        node.addKnob(k)
        knobs[ch] = k

    for row in rows:
        f = int(row["frame"]) + frame_offset
        for ch, k in knobs.items():
            k.setValueAt(float(row[ch]), f)

    if crop_json_path:
        with open(crop_json_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        print(f"[GNM-PRO] Loaded crop_transform.json: {meta['frame_count']} frames, source {meta['source_size']}")

    print(f"[GNM-PRO] Created '{node.name()}' with {len(channels)} animated curves.")


if __name__ == "__main__":
    create_gnm_controller(CSV_PATH, CROP_JSON_PATH, FRAME_OFFSET)
