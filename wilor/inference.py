from argparse import ArgumentParser, Namespace
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO

from .datasets.vitdet_dataset import ViTDetDataset
from .models import load_wilor
from .utils import recursive_to


def add_model_arguments(parser: ArgumentParser) -> None:
    parser.add_argument('--model-dir', type=Path, default=Path('weights/WiLoR-Plus-HandVista'))
    parser.add_argument('--checkpoint', type=Path, help='Override the checkpoint in --model-dir.')
    parser.add_argument('--cfg', type=Path, help='Override inference.yaml in --model-dir.')
    parser.add_argument('--mano-root', type=Path, default=Path('_DATA'), help='Root for MANO paths in inference.yaml.')
    parser.add_argument('--detector', type=Path, default=Path('weights/detector.pt'))
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:<index>.')


def read_image(path: Path):
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f'Could not read image: {path}')
    return image


class HandReconstructor:
    def __init__(self, args: Namespace):
        device_name = args.device
        if device_name == 'auto':
            device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device_name)
        checkpoint = args.checkpoint or args.model_dir / 'wilor_plus_handvista.ckpt'
        cfg_path = args.cfg or args.model_dir / 'inference.yaml'
        for path in (checkpoint, cfg_path, args.detector):
            if not path.is_file():
                raise FileNotFoundError(path)
        print(f'Loading {checkpoint} and {args.detector} on {self.device}', flush=True)
        self.model, self.cfg = load_wilor(checkpoint, cfg_path, args.mano_root)
        self.model.to(self.device)
        self.detector = YOLO(str(args.detector)).to(self.device)

    def detect(self, image, confidence):
        return self.detector(image, conf=confidence, verbose=False)[0].boxes

    def reconstruct(self, image, boxes, right, ratio, intrinsics=None, batch_size=16):
        dataset = ViTDetDataset(self.cfg, image, boxes, right, rescale_factor=ratio, cam_int=intrinsics)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        for batch in dataloader:
            batch = recursive_to(batch, self.device)
            with torch.no_grad():
                output = self.model(batch)
            yield batch, output
