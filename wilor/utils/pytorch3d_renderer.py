import numpy as np
import torch
from pytorch3d.renderer import (
    Materials,
    MeshRasterizer,
    MeshRenderer,
    PointLights,
    RasterizationSettings,
    SoftPhongShader,
    TexturesVertex,
)
from pytorch3d.structures import Meshes, join_meshes_as_scene
from pytorch3d.utils import cameras_from_opencv_projection


@torch.inference_mode()
def render_mesh_overlay(image, hands, focal_length, mesh_color, opacity, device):
    """Project camera-space hand meshes onto an original-size BGR image."""
    height, width = image.shape[:2]
    vertices = torch.as_tensor(np.stack([verts for verts, _ in hands]), dtype=torch.float32, device=device)
    faces = torch.as_tensor(np.stack([triangles for _, triangles in hands]), dtype=torch.int64, device=device)
    textures = TexturesVertex(verts_features=vertices.new_tensor(mesh_color).expand_as(vertices))
    scene = join_meshes_as_scene(Meshes(verts=vertices, faces=faces, textures=textures))

    intrinsics = vertices.new_tensor([[
        [focal_length, 0, width / 2],
        [0, focal_length, height / 2],
        [0, 0, 1],
    ]])
    cameras = cameras_from_opencv_projection(
        torch.eye(3, device=device).unsqueeze(0), vertices.new_zeros((1, 3)),
        intrinsics, vertices.new_tensor([[height, width]]),
    )
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(raster_settings=RasterizationSettings(
            image_size=(height, width), blur_radius=1e-5, faces_per_pixel=1,
        )),
        shader=SoftPhongShader(device=device),
    )
    rgba = renderer(
        scene, cameras=cameras, materials=Materials(device=device, shininess=0),
        lights=PointLights(device=device, location=[(0.0, -3.0, -2.0)]),
    )[0].cpu().numpy()
    mask = rgba[..., 3] > 0
    mesh_bgr = rgba[..., :3][mask][:, ::-1] * 255
    overlay = image.copy()
    overlay[mask] = np.rint((1 - opacity) * image[mask] + opacity * mesh_bgr).clip(0, 255).astype(np.uint8)
    return overlay
