from pathlib import Path
import sys

import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "models" / "VGGT-omega"))
from visual_util import predictions_to_glb


def make_point_cloud_previewable(scene: trimesh.Scene) -> None:
    offsets = np.array(
        [
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
        ],
        dtype=np.float64,
    )
    offsets /= np.linalg.norm(offsets[0])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])

    for name, geometry in list(scene.geometry.items()):
        if not isinstance(geometry, trimesh.points.PointCloud):
            continue

        vertices = np.asarray(geometry.vertices)
        colors = np.asarray(geometry.colors)
        bounds = np.ptp(vertices, axis=0)
        radius = max(float(np.linalg.norm(bounds)) * 0.0015, 1e-4)
        mesh_vertices = (vertices[:, None, :] + radius * offsets).reshape(-1, 3)
        mesh_faces = (
            faces[None, :, :] + 4 * np.arange(len(vertices))[:, None, None]
        ).reshape(-1, 3)
        scene.geometry[name] = trimesh.Trimesh(
            vertices=mesh_vertices,
            faces=mesh_faces,
            vertex_colors=np.repeat(colors, 4, axis=0),
            process=False,
        )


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
make_point_cloud_previewable(scene)
scene.export(output_path)
print(f"Saved {output_path}")
