from pathlib import Path

import torch
from yacs.config import CfgNode

from .wilor import WiLoR


def load_wilor(checkpoint_path: Path, cfg_path: Path, mano_root: Path) -> tuple[WiLoR, CfgNode]:
    cfg = CfgNode(new_allowed=True)
    cfg.merge_from_file(str(cfg_path))
    cfg.MANO.MODEL_PATH = str(mano_root / cfg.MANO.MODEL_PATH)
    cfg.MANO.MEAN_PARAMS = str(mano_root / cfg.MANO.MEAN_PARAMS)
    cfg.freeze()

    model = WiLoR(cfg)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    missing, unexpected = model.load_state_dict(checkpoint['state_dict'], strict=False, assign=True)
    missing_weights = [key for key in missing if not key.startswith('mano.')]
    if missing_weights or unexpected:
        raise RuntimeError(f'Incompatible checkpoint: missing={missing_weights}, unexpected={unexpected}')
    return model.eval(), cfg
