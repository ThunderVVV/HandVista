from argparse import ArgumentParser, BooleanOptionalAction
import math
from pathlib import Path
import subprocess
import sys

from benchmarks.data import FREIHAND_SIZE, HO3D_SIZES
from benchmarks.print_scores import write_score_row
from wilor.inference import add_model_arguments


SET_SIZES = {'freihand': FREIHAND_SIZE, **{f'ho3d-{version}': size for version, size in HO3D_SIZES.items()}}


def predict(args, predictions):
    if args.dataset == 'freihand':
        command = ['benchmarks.eval_wilor_freihand', '--freihand_path', str(args.data)]
    else:
        command = ['benchmarks.pred_ho3d_wilor', str(args.data), '--version', args.dataset.split('-')[1]]
    command.extend([
        '--out', str(predictions), '--num-shards', str(args.num_shards), '--shard-id', str(args.shard_id),
        '--model-dir', str(args.model_dir), '--mano-root', str(args.mano_root), '--detector', str(args.detector),
        '--device', args.device,
        '--recenter-yolo-bbox' if args.recenter_yolo_bbox else '--no-recenter-yolo-bbox',
    ])
    for option, value in (('--rescale', args.ratio), ('--checkpoint', args.checkpoint), ('--cfg', args.cfg)):
        if value is not None:
            command.extend([option, str(value)])
    subprocess.run([sys.executable, '-m', *command], check=True)


def score(args, predictions):
    if args.num_shards > 1:
        subprocess.run([
            sys.executable, '-m', 'benchmarks.merge_shard_preds', '--prefix', str(predictions),
            '--num-shards', str(args.num_shards), '--out', str(predictions), '--expected', str(SET_SIZES[args.dataset]),
        ], check=True)
    if not predictions.is_file():
        raise FileNotFoundError(predictions)
    if args.dataset == 'freihand':
        from benchmarks.score_freihand import main as score_freihand

        score_freihand(args.ground_truth or args.data, predictions.parent, args.out_dir, predictions.name)
    else:
        from benchmarks.score_ho3d import main as score_ho3d

        score_ho3d(args.ground_truth or args.data / 'gt', predictions.parent, args.out_dir,
                   args.dataset.split('-')[1], predictions.name, workers=args.workers)
    write_score_row(args.dataset, args.out_dir)


def main():
    parser = ArgumentParser(description='Reproduce the HandVista evaluation on FreiHAND or HO-3D.')
    parser.add_argument('dataset', choices=SET_SIZES)
    parser.add_argument('--data', type=Path, required=True, help='Evaluation dataset root.')
    parser.add_argument('--ground-truth', type=Path, help='Directory containing evaluation_xyz.json and evaluation_verts.json.')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--ratio', '--rescale', type=float, help='Crop scale (default: FreiHAND 1.0, HO-3D 0.95).')
    parser.add_argument('--recenter-yolo-bbox', action=BooleanOptionalAction, default=True)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--workers', type=int, default=16, help='HO-3D CPU workers for scoring.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--predict-only', action='store_true')
    mode.add_argument('--score-only', action='store_true', help='Score existing predictions; merges shards if --num-shards > 1.')
    add_model_arguments(parser)
    args = parser.parse_args()

    if not 0 <= args.shard_id < args.num_shards <= SET_SIZES[args.dataset]:
        parser.error('Require 0 <= --shard-id < --num-shards <= dataset size.')
    if args.num_shards > 1 and not (args.predict_only or args.score_only):
        parser.error('Run each shard with --predict-only, then use --score-only to merge and score.')
    if args.workers < 1:
        parser.error('--workers must be positive.')
    if args.ratio is not None and (not math.isfinite(args.ratio) or args.ratio <= 0):
        parser.error('--ratio must be finite and positive.')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions = args.out_dir / 'predictions.json'
    if not args.score_only:
        predict(args, predictions)
    if not args.predict_only:
        score(args, predictions)


if __name__ == '__main__':
    main()
