import numpy as np
import torch
import trimesh


WRIST_CAP_FACES = np.array([
    [92, 38, 234], [234, 38, 239], [38, 122, 239], [239, 122, 279],
    [122, 118, 279], [279, 118, 215], [118, 117, 215], [215, 117, 214],
    [117, 119, 214], [214, 119, 121], [119, 120, 121], [121, 120, 78],
    [120, 108, 78], [78, 108, 79],
])


def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length=5000.):
    img_width, img_height = img_size[:, 0], img_size[:, 1]
    center_x, center_y = box_center[:, 0], box_center[:, 1]
    scale = box_size * cam_bbox[:, 0] + 1e-9
    depth = 2 * focal_length / scale
    trans_x = 2 * (center_x - img_width / 2) / scale + cam_bbox[:, 1]
    trans_y = 2 * (center_y - img_height / 2) / scale + cam_bbox[:, 2]
    return torch.stack([trans_x, trans_y, depth], dim=-1)


def vertices_to_trimesh(vertices_cam, faces, mesh_color, is_right):
    """Close the wrist and retain the demo's OBJ coordinate convention."""
    cap_faces = WRIST_CAP_FACES if is_right else WRIST_CAP_FACES[:, [0, 2, 1]]
    mesh = trimesh.Trimesh(
        vertices=vertices_cam,
        faces=np.concatenate([faces, cap_faces]),
        vertex_colors=np.tile((*mesh_color, 1.0), (len(vertices_cam), 1)),
    )
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    return mesh
