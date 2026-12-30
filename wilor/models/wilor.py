from typing import Dict

import torch
from torch import nn
from yacs.config import CfgNode

from ..utils.geometry import convert_to_full_img_cam, perspective_projection, safe_camera_scale, trans_points2d
from .backbones import vit
from .heads import RefineNet
from .mano_wrapper import MANO


class WiLoR(nn.Module):
    def __init__(self, cfg: CfgNode):
        super().__init__()
        self.cfg = cfg
        self.backbone = vit(cfg)
        self.refine_net = RefineNet(cfg, feat_dim=1280, upscale=3)
        self.mano = MANO(**{key.lower(): value for key, value in cfg.MANO.items()})
        self.register_buffer('initialized', torch.tensor(False))

    def forward(self, batch: Dict) -> Dict:
        x = batch['img']
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype
        use_real_focal = self.cfg.MODEL.get('USE_REAL_FOCAL', False)
        use_bbox_token = self.cfg.MODEL.get('USE_BBOX_TOKEN', False)
        focal_px = None
        if use_real_focal or use_bbox_token:
            img_size = batch['img_size']
            img_w = img_size[:, 0]
            img_h = img_size[:, 1]
            box_center = batch['box_center']
            box_size = batch['box_size']
            cam_fx = batch['cam_int'][:, 0, 0]
            has_cam_int = batch['has_cam_int'].reshape(batch_size)
            fixed_focal = torch.full_like(cam_fx, float(self.cfg.EXTRA.FOCAL_LENGTH))
            if use_real_focal:
                focal_px = torch.where(has_cam_int > 0.5, cam_fx, fixed_focal)
            else:
                focal_px = fixed_focal
        bbox_info = None
        if use_bbox_token:
            bbox_info = torch.stack([(box_center[:, 0] - img_w / 2.0) / focal_px, (box_center[:, 1] - img_h / 2.0) / focal_px, box_size / focal_px], dim=-1).to(dtype)
        temp_mano_params, pred_cam, pred_mano_feats, vit_out = self.backbone(
            x[:, :, :, 32:-32], bbox_info=bbox_info,
        )
        focal_length = self.cfg.EXTRA.FOCAL_LENGTH * torch.ones(batch_size, 2, device=device, dtype=dtype)
        temp_mano_params['global_orient'] = temp_mano_params['global_orient'].reshape(batch_size, -1, 3, 3)
        temp_mano_params['hand_pose'] = temp_mano_params['hand_pose'].reshape(batch_size, -1, 3, 3)
        temp_mano_params['betas'] = temp_mano_params['betas'].reshape(batch_size, -1)
        temp_mano_output = self.mano(**{key: value.float() for key, value in temp_mano_params.items()}, pose2rot=False)
        temp_vertices = temp_mano_output.vertices
        pred_mano_params, pred_cam = self.refine_net(vit_out, temp_vertices, pred_cam, pred_mano_feats, focal_length)
        output = {}
        output['pred_cam'] = pred_cam
        output['pred_mano_params'] = {key: value.clone() for key, value in pred_mano_params.items()}
        pred_mano_params['global_orient'] = pred_mano_params['global_orient'].reshape(batch_size, -1, 3, 3)
        pred_mano_params['hand_pose'] = pred_mano_params['hand_pose'].reshape(batch_size, -1, 3, 3)
        pred_mano_params['betas'] = pred_mano_params['betas'].reshape(batch_size, -1)
        mano_output = self.mano(**{key: value.float() for key, value in pred_mano_params.items()}, pose2rot=False)
        pred_keypoints_3d = mano_output.joints
        pred_vertices = mano_output.vertices
        output['pred_keypoints_3d'] = pred_keypoints_3d.reshape(batch_size, -1, 3)
        output['pred_vertices'] = pred_vertices.reshape(batch_size, -1, 3)
        if use_real_focal:
            pred_cam_scale = pred_cam[:, 0].float()
            pred_cam_scale_safe = safe_camera_scale(pred_cam_scale)
            min_projection_depth = 0.01
            min_camera_z = (min_projection_depth - pred_keypoints_3d[..., 2].amin(dim=1)).clamp_min(min_projection_depth)
            max_cam_scale = 2.0 * focal_px.float() / (box_size.float() * min_camera_z)
            pred_cam_scale_safe = torch.minimum(pred_cam_scale_safe, max_cam_scale)
            pred_cam_for_projection = torch.cat([pred_cam_scale_safe.unsqueeze(-1), pred_cam[:, 1:].float()], dim=-1)
            cam_t = convert_to_full_img_cam(pred_cam_for_projection, box_size, box_center, img_w, img_h, focal_px)
            focal_full = torch.stack([focal_px, focal_px], dim=-1).to(dtype)
            camera_center = torch.stack([img_w / 2.0, img_h / 2.0], dim=-1).to(dtype)
            pred_kp2d_full = perspective_projection(pred_keypoints_3d, translation=cam_t, focal_length=focal_full, camera_center=camera_center)
            trans = batch['_trans'].to(pred_kp2d_full.dtype)
            pred_keypoints_2d = trans_points2d(pred_kp2d_full, trans) / self.cfg.MODEL.IMAGE_SIZE - 0.5
            pred_cam_t = cam_t
            output['focal_length'] = focal_full
        else:
            pred_cam_scale = pred_cam[:, 0]
            pred_cam_scale_safe = safe_camera_scale(pred_cam_scale)
            cam_scale_denom = self.cfg.MODEL.IMAGE_SIZE * pred_cam_scale_safe + 1e-09
            pred_cam_t = torch.stack([pred_cam[:, 1], pred_cam[:, 2], 2 * focal_length[:, 0] / cam_scale_denom], dim=-1)
            pred_keypoints_2d = perspective_projection(pred_keypoints_3d.reshape(-1, pred_keypoints_3d.shape[1], 3), translation=pred_cam_t.reshape(-1, 3), focal_length=focal_length.reshape(-1, 2) / self.cfg.MODEL.IMAGE_SIZE)
            output['focal_length'] = focal_length
        output['pred_cam_t'] = pred_cam_t
        output['pred_keypoints_2d'] = pred_keypoints_2d.reshape(batch_size, -1, 2)
        return output
