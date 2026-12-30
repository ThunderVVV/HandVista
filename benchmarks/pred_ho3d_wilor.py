from __future__ import print_function, unicode_literals
import os
from tqdm import tqdm
import torch
import argparse
import numpy as np
import json
from .data import HO3D_SIZES, read_RGB_img, read_annotation
from ultralytics import YOLO
from wilor.models import load_wilor
from wilor.inference import add_model_arguments
from wilor.utils import recursive_to
from wilor.datasets.vitdet_dataset import ViTDetDataset


def main(base_path, pred_out_path, model, model_cfg, detector, device, version,
         start=None, end=None, rescale=0.95, recenter_yolo_bbox=True):
    """
        Main eval loop: Iterates over all evaluation samples and saves the corresponding predictions.
        start/end: Optional bounds of a contiguous prediction shard [start, end).
    """
    set_name = 'evaluation'

    # init output containers
    xyz_pred_list, verts_pred_list = list(), list()

    # read list of evaluation files
    with open(os.path.join(base_path, set_name+'.txt')) as f:
        file_list = f.readlines()
    file_list = [f.strip() for f in file_list]

    n_total = HO3D_SIZES[version]
    assert len(file_list) == n_total, '%s.txt has the wrong number of samples.' % set_name

    if start is None:
        start = 0
    if end is None:
        end = n_total
    print('[ho3d] idx range [%d, %d) of %d' % (start, end, n_total))

    # iterate over the dataset once
    for idx in tqdm(range(start, end), desc='ho3d'):
        if idx >= n_total:
            break

        seq_name = file_list[idx].split('/')[0]
        file_id = file_list[idx].split('/')[1]

        # load input image
        img = read_RGB_img(base_path, seq_name, file_id, set_name)
        aux_info = read_annotation(base_path, seq_name, file_id, set_name)

        # use some algorithm for prediction
        xyz, verts = pred_wilor(
            img,
            aux_info,
            model,
            model_cfg,
            detector,
            device,
            rescale=rescale,
            recenter_yolo_bbox=recenter_yolo_bbox,
        )

        # simple check if xyz and verts are in opengl coordinate system
        if np.all(xyz[:,2]>0) or np.all(verts[:,2]>0):
            print(xyz.shape, xyz)
            raise Exception('It appears the pose estimates are not in OpenGL coordinate system. Please read README.txt in dataset folder. Aborting!')

        xyz_pred_list.append(xyz)
        verts_pred_list.append(verts)

    # dump results
    dump(pred_out_path, xyz_pred_list, verts_pred_list)


def dump(pred_out_path, xyz_pred_list, verts_pred_list):
    """ Save predictions into a json file. """
    # make sure its only lists
    xyz_pred_list = [x.tolist() for x in xyz_pred_list]
    verts_pred_list = [x.tolist() for x in verts_pred_list]

    # save to a json
    with open(pred_out_path, 'w') as fo:
        json.dump(
            [
                xyz_pred_list,
                verts_pred_list
            ], fo)
    print('Dumped %d joints and %d verts predictions to %s' % (len(xyz_pred_list), len(verts_pred_list), pred_out_path))



def pred_wilor(img, aux_info, model, model_cfg, detector, device, rescale=0.95,
               recenter_yolo_bbox=True):
    """ Predict joints and vertices from a given sample.
        img: BGR image loaded by OpenCV.
        aux_info: dictionary containing the original-image camera matrix.
    """
    results = detector(img, conf = 0.2, verbose=False)[0]
    if len(results) > 0:
        boxes = results[0].boxes.data.cpu().detach().numpy()[0, :4].reshape(1, -1).astype(np.int32)
        if recenter_yolo_bbox:
            detector_center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
        boxes[:, :2] -= np.int32(0.1 * boxes[:, :2])
        boxes[:, 2:] += np.int32(0.1 * boxes[:, 2:])
        if recenter_yolo_bbox:
            half_size = (boxes[:, 2:] - boxes[:, :2]) * 0.5
            boxes = np.concatenate([detector_center - half_size, detector_center + half_size], axis=1)
    else:
        print('No hand detected; using the fallback box.')
        boxes = np.stack([[0, 0, img.shape[0], img.shape[1]]])

    right = np.stack([[1.]])
    # Run reconstruction on all detected hands
    # Use the original-image camera intrinsics.
    cam_int = np.asarray(aux_info['camMat'], dtype=np.float32).copy()
    dataset = ViTDetDataset(model_cfg, img, boxes, right, rescale_factor=rescale, cam_int=cam_int)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    for batch in dataloader:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = model(batch)

        batch_size = batch['img'].shape[0]
        for n in range(batch_size):
            verts  = out['pred_vertices'][n].detach().cpu().numpy()
            xyz = out['pred_keypoints_3d'][n].detach().cpu().numpy()
            if n > 0 :
              print('Error Multiple Hands detected')

    xyz = xyz - xyz[0]
    xyz = xyz[[0,5,6,7,9,10,11,17,18,19,13,14,15,1,2,3,4,8,12,16,20]]

    return xyz, verts

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Predict HO-3D joints and meshes using YOLO hand boxes.')
    parser.add_argument('base_path', type=str,
                        help='Path to where the HO3D dataset is located.')
    parser.add_argument('--out', type=str, default='pred.json',
                        help='File to save the predictions.')
    parser.add_argument('--version', type=str, choices=['v2', 'v3'], default='v2',
                        help='version number')
    parser.add_argument('--num-shards', type=int, default=1, help='Number of prediction shards.')
    parser.add_argument('--shard-id', type=int, default=0, help='Zero-based shard index.')
    parser.add_argument('--rescale', type=float, default=0.95, help='Crop scale (default: 0.95).')
    parser.add_argument('--recenter-yolo-bbox', action=argparse.BooleanOptionalAction, default=True,
                        help='Keep the detector-box center after padding (default: enabled).')
    add_model_arguments(parser)
    args = parser.parse_args()

    detector_path   = str(args.detector)
    checkpoint_path = args.checkpoint or args.model_dir / 'wilor_plus_handvista.ckpt'
    cfg_path        = args.cfg or args.model_dir / 'inference.yaml'
    num_shards      = args.num_shards
    shard_id        = args.shard_id
    assert num_shards >= 1 and 0 <= shard_id < num_shards, \
        f'Invalid shard arguments: num_shards={num_shards}, shard_id={shard_id}'

    out_path = args.out
    # Each shard writes <out>.shardXX.json for merge_shard_preds.py.
    if num_shards > 1:
        out_path = f'{out_path}.shard{shard_id:02d}.json'
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    model, model_cfg = load_wilor(checkpoint_path, cfg_path, args.mano_root)
    model = model.to(device)
    model.eval()
    detector = YOLO(detector_path).to(device)

    # Split into contiguous intervals to preserve the original order when merging.
    n_total = HO3D_SIZES[args.version]
    start = shard_id * n_total // num_shards
    end   = (shard_id + 1) * n_total // num_shards

    # call with a predictor function
    main(
        args.base_path,
        out_path,
        model = model,
        model_cfg=model_cfg,
        detector = detector,
        device=device,
        version=args.version,
        start=start,
        end=end,
        rescale=args.rescale,
        recenter_yolo_bbox=args.recenter_yolo_bbox,
    )
