import json
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

from wilor.inference import HandReconstructor, add_model_arguments, read_image
from wilor.utils.renderer import vertices_to_trimesh


MESH_COLOR = (0.25098039, 0.27411765, 0.65882353)
DEMO_RESCALE_FACTOR = 1.0


def detect_hand_boxes(reconstructor, image):
    """Use the WiLoR-Plus demo's integer coordinate padding."""
    detections = reconstructor.detect(image, confidence=0.2)
    boxes = detections.xyxy.cpu().numpy().astype(np.int32)
    boxes[:, :2] -= np.int32(0.1 * boxes[:, :2])
    boxes[:, 2:] += np.int32(0.1 * boxes[:, 2:])
    right = detections.cls.cpu().numpy() > 0.5
    return boxes.astype(np.float32), right


def load_intrinsics(path, image_paths):
    data = json.loads(path.read_text(encoding='utf-8'))
    matrices = {}
    for image_path in image_paths:
        name = image_path.name
        if isinstance(data, dict) and name not in data:
            raise ValueError(f'no camera matrix for {name}')
        intrinsics = np.asarray(data[name] if isinstance(data, dict) else data, dtype=np.float32)
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all() or intrinsics[0, 0] <= 0:
            raise ValueError(f'{name}: expected a finite 3x3 camera matrix with positive fx')
        matrices[name] = intrinsics
    return matrices


def reconstruct_camera_vertices(reconstructor, image, boxes, right, rescale_factor, intrinsics):
    """Reconstruct left hands as right hands in a mirrored camera frame."""
    width = image.shape[1]
    focal_length = float(intrinsics[0, 0])
    camera_vertices = [None] * len(boxes)

    for is_right in (True, False):
        indices = np.flatnonzero(right == is_right)
        if not len(indices):
            continue
        group_image = image
        group_boxes = boxes[indices]
        group_intrinsics = intrinsics
        if not is_right:
            group_image = image[:, ::-1].copy()
            group_boxes[:, [0, 2]] = width - group_boxes[:, [2, 0]]
            group_intrinsics = intrinsics.copy()
            group_intrinsics[0, 2] = width - intrinsics[0, 2]

        canonical_right = np.ones(len(indices), dtype=np.float32)
        for batch, output in reconstructor.reconstruct(
            group_image, group_boxes, canonical_right, rescale_factor, group_intrinsics,
        ):
            vertices = (output['pred_vertices'] + output['pred_cam_t'][:, None, :]).cpu().numpy()
            if not is_right:
                vertices[..., 0] *= -1
            for index, mesh in zip(indices[batch['personid'].cpu().numpy()], vertices):
                camera_vertices[index] = mesh

    return camera_vertices, focal_length


def main():
    parser = ArgumentParser(description='Detect and reconstruct hands in an image directory.')
    parser.add_argument('--img-folder', '--img_folder', type=Path, required=True)
    parser.add_argument('--out-folder', '--out_folder', type=Path, default=Path('outputs/demo'))
    parser.add_argument('--save-mesh', '--save_mesh', action='store_true', help='Export each mesh as an OBJ.')
    parser.add_argument('--no-render', action='store_true', help='Skip mesh overlays; use with --save-mesh.')
    parser.add_argument('--alpha', type=float, default=0.9, help='Mesh overlay opacity between 0 and 1.')
    parser.add_argument('--rescale-factor', '--rescale_factor', type=float, default=DEMO_RESCALE_FACTOR,
                        help='Crop scale after box padding (default: %(default)s).')
    parser.add_argument('--intrinsics', type=Path, required=True,
                        help='Camera intrinsics in input-image pixels: JSON with one 3x3 matrix or a filename-to-matrix mapping.')
    add_model_arguments(parser)
    args = parser.parse_args()
    if args.no_render and not args.save_mesh:
        parser.error('--no-render requires --save-mesh.')
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha must be between 0 and 1.')
    if not args.rescale_factor > 0:
        parser.error('--rescale-factor must be positive.')
    paths = sorted(path for path in args.img_folder.iterdir() if path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not paths:
        parser.error(f'No supported images in {args.img_folder}.')
    try:
        intrinsics = load_intrinsics(args.intrinsics, paths)
    except (OSError, TypeError, ValueError, OverflowError) as error:
        parser.error(f'--intrinsics: {error}')

    if not args.no_render:
        try:
            from wilor.utils.pytorch3d_renderer import render_mesh_overlay
        except (ImportError, OSError) as error:
            parser.error(f'Overlays require a compatible PyTorch3D build ({error}). See README.md or use --no-render --save-mesh.')

    args.out_folder.mkdir(parents=True, exist_ok=True)
    reconstructor = HandReconstructor(args)
    faces = reconstructor.model.mano.faces
    faces_left = faces[:, ::-1].copy()

    for path in paths:
        image = read_image(path)
        boxes, right = detect_hand_boxes(reconstructor, image)
        if not len(boxes):
            print(f'{path.name}: no hands detected')
            continue
        camera_vertices, focal_length = reconstruct_camera_vertices(
            reconstructor, image, boxes, right, args.rescale_factor, intrinsics[path.name],
        )
        hands = [
            (vertices, faces if is_right else faces_left)
            for vertices, is_right in zip(camera_vertices, right)
        ]
        if args.save_mesh:
            for index, ((vertices_cam, mesh_faces), is_right) in enumerate(zip(hands, right)):
                mesh = vertices_to_trimesh(vertices_cam, mesh_faces, MESH_COLOR, is_right)
                mesh.export(args.out_folder / f'{path.stem}_{index}.obj')
        if not args.no_render:
            overlay = render_mesh_overlay(
                image, hands, focal_length, MESH_COLOR, args.alpha, reconstructor.device,
            )
            out_image = args.out_folder / f'{path.stem}.jpg'
            if not cv2.imwrite(str(out_image), overlay):
                raise OSError(f'Could not write render: {out_image}')
        print(f'{path.name}: reconstructed {len(hands)} hands')


if __name__ == '__main__':
    main()
