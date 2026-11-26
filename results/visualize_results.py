from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "models" / "VGGT-omega"))
from visual_util import predictions_to_glb

input_path = Path(__file__).resolve().parent / "out_video1.npz"
output_path = input_path.with_suffix(".glb")

with np.load(input_path) as data:
    predictions = {key: data[key] for key in data.files}

scene = predictions_to_glb(
    predictions,
    conf_thres=20,
    show_cam=True,
    max_points=300_000,
)
scene.export(output_path)
print(f"Saved {output_path}")
