import os
import torch
import cv2
import argparse
import numpy as np
import json
from tqdm import tqdm
from ultralytics import YOLO
from wilor.models import load_wilor
from wilor.inference import add_model_arguments
from wilor.utils import recursive_to
from wilor.datasets.vitdet_dataset import ViTDetDataset


parser = argparse.ArgumentParser(description='Predict FreiHAND joints and meshes using YOLO hand boxes.')
parser.add_argument('--freihand_path', required=True, help='FreiHAND evaluation dataset root.')
parser.add_argument('--out', default='./pred_wilor.json', help='Prediction JSON path.')
parser.add_argument('--num-shards', type=int, default=1, help='Number of prediction shards.')
parser.add_argument('--shard-id', type=int, default=0, help='Zero-based shard index.')
parser.add_argument('--rescale', type=float, default=1.0, help='Crop scale (default: 1.0).')
parser.add_argument('--recenter-yolo-bbox', action=argparse.BooleanOptionalAction, default=True,
                    help='Keep the detector-box center after padding (default: enabled).')
add_model_arguments(parser)
args = parser.parse_args()

freihand_path   = args.freihand_path
out_path        = args.out
detector_path   = str(args.detector)
checkpoint_path = args.checkpoint or args.model_dir / 'wilor_plus_handvista.ckpt'
cfg_path        = args.cfg or args.model_dir / 'inference.yaml'
num_shards      = args.num_shards
shard_id        = args.shard_id
assert num_shards >= 1 and 0 <= shard_id < num_shards, \
    f'Invalid shard arguments: num_shards={num_shards}, shard_id={shard_id}'
# Each shard writes <out>.shardXX.json for merge_shard_preds.py.
if num_shards > 1:
    out_path = f'{out_path}.shard{shard_id:02d}.json'
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)


rescale   = args.rescale
print('rescale_factor:' , rescale)

model, model_cfg = load_wilor(checkpoint_path, cfg_path, args.mano_root)

device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
model = model.to(device)
model.eval()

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


with open(os.path.join(freihand_path, 'evaluation_K.json')) as intrinsics_file:
    K = np.array(json.load(intrinsics_file))


xyz_pred_list = []
verts_pred_list= []

detector = YOLO(detector_path).to(device)

# Split into contiguous intervals to preserve the original order when merging.
n_total = len(K)
start = shard_id * n_total // num_shards
end   = (shard_id + 1) * n_total // num_shards
print(f'[frei shard {shard_id}/{num_shards}] idx range [{start}, {end}) of {n_total}')

for idx in tqdm(range(start, end), desc=f'frei[shard {shard_id}]'):
    image_path = os.path.join(freihand_path, 'evaluation', 'rgb', '%08d.jpg' % idx)
    img_cv2 = cv2.imread(image_path)
    if img_cv2 is None:
        raise OSError(f'Could not read FreiHAND image: {image_path}')

    results = detector(img_cv2, conf = 0.2, verbose=False)[0]
    if len(results) > 0:
        boxes = results[0].boxes.data.cpu().detach().numpy()[0, :4].reshape(1, -1).astype(np.int32)
        if args.recenter_yolo_bbox:
            detector_center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
        boxes[:, :2] -= np.int32(0.1 * boxes[:, :2])
        boxes[:, 2:] += np.int32(0.1 * boxes[:, 2:])
        if args.recenter_yolo_bbox:
            half_size = (boxes[:, 2:] - boxes[:, :2]) * 0.5
            boxes = np.concatenate([detector_center - half_size, detector_center + half_size], axis=1)
    else:
        boxes = np.stack([[0, 0, img_cv2.shape[0], img_cv2.shape[1]]])

    right = np.stack([[1.]])
    # Run reconstruction on all detected hands
    # Use the original-image camera intrinsics.
    dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=rescale, cam_int=K[idx])
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    for batch in dataloader:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = model(batch)

        batch_size = batch['img'].shape[0]
        for n in range(batch_size):
            verts  = out['pred_vertices'][n].detach().cpu().numpy()
            joints = out['pred_keypoints_3d'][n].detach().cpu().numpy()

            joints = joints - joints[0]
            verts  = verts  - joints[0]

            xyz_pred_list.append(joints)
            verts_pred_list.append(verts)

dump(out_path, xyz_pred_list, verts_pred_list)
