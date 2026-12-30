#!/usr/bin/env python
"""Merge [joints, vertices] prediction JSON shards in index order.

The prediction scripts write <prefix>.shardXX.json for each shard.
"""
import os
import sys
import json
import argparse


def main():
    parser = argparse.ArgumentParser(description='Merge predictions in shard order.')
    parser.add_argument('--prefix', required=True,
                        help='Original prediction --out path, before the shard suffix.')
    parser.add_argument('--num-shards', type=int, required=True, help='Number of shards.')
    parser.add_argument('--out', required=True, help='Merged JSON path.')
    parser.add_argument('--expected', type=int, default=-1,
                        help='Check the total against this sample count when positive.')
    args = parser.parse_args()

    xyz_all, verts_all = [], []
    for shard_id in range(args.num_shards):
        shard_path = f'{args.prefix}.shard{shard_id:02d}.json'
        if not os.path.exists(shard_path):
            print(f'Missing shard file: {shard_path}', file=sys.stderr)
            sys.exit(1)
        with open(shard_path) as f:
            xyz_list, verts_list = json.load(f)
        assert len(xyz_list) == len(verts_list), \
            f'{shard_path} joint and mesh counts differ: {len(xyz_list)} vs {len(verts_list)}'
        xyz_all.extend(xyz_list)
        verts_all.extend(verts_list)
        print(f'[merge] shard {shard_id:02d}: {len(xyz_list)} samples from {shard_path}')

    if args.expected > 0 and len(xyz_all) != args.expected:
        print(f'Merged {len(xyz_all)} samples but expected {args.expected}.',
              file=sys.stderr)
        sys.exit(1)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump([xyz_all, verts_all], f)
    print(f'[merge] Wrote {len(xyz_all)} samples from {args.num_shards} shards to {args.out}')


if __name__ == '__main__':
    main()
