#!/usr/bin/env python3
"""Execute perception, alignment and progress stages with explicit provenance."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--perception-checkpoint', type=Path, required=True)
    parser.add_argument('--progress-checkpoint', type=Path, required=True)
    parser.add_argument('--alignment-mode', choices=('controlled', 'autonomous'), required=True)
    parser.add_argument('--controlled-transform', type=Path)
    parser.add_argument('--controlled-correspondences', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--allow-single-branch', action='store_true')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('output directory already exists')
    if args.alignment_mode == 'controlled' and (not args.controlled_transform or not args.controlled_correspondences):
        parser.error('controlled mode requires the explicit transform and component correspondences')
    if args.alignment_mode == 'autonomous' and (args.controlled_transform or args.controlled_correspondences):
        parser.error('autonomous mode does not accept controlled alignment inputs')
    scripts = Path(__file__).resolve().parent
    args.output_dir.mkdir(parents=True)
    common = ['--manifest', str(args.manifest)]
    if args.dataset_root:
        common += ['--dataset-root', str(args.dataset_root)]
    def run(script, arguments):
        subprocess.run([sys.executable, str(scripts / script), *arguments], check=True)
    perception = args.output_dir / 'perception'
    run('infer_perception.py', common + ['--checkpoint', str(args.perception_checkpoint), '--device', args.device,
                                         '--output-dir', str(perception)])
    if args.alignment_mode == 'controlled':
        geometry = args.output_dir / 'controlled_geometry'
        run('export_controlled_geometry.py', common + ['--output-dir', str(geometry)])
        alignment_args = ['--input-mode', 'controlled_geometry', '--controlled-transform', str(args.controlled_transform),
                          '--controlled-correspondences', str(args.controlled_correspondences)]
        mode = 'CONTROLLED_ORACLE'
    else:
        geometry = perception
        alignment_args = ['--input-mode', 'learned_perception']
        mode = 'AUTONOMOUS_ESTIMATED'
    alignment = args.output_dir / 'alignment'
    run('align_geometry.py', common + ['--perception-output-dir', str(geometry), '--output-dir', str(alignment)] + alignment_args)
    progress = args.output_dir / 'progress'
    progress.mkdir()
    for scene in sorted(alignment.glob('*.json')):
        arguments = ['--aligned-scene', str(scene.with_suffix('')), '--checkpoint', str(args.progress_checkpoint),
                     '--mode', mode, '--method', 'confidence', '--output', str(progress / scene.name)]
        if args.allow_single_branch:
            arguments.append('--allow-single-branch')
        run('run_progress_pipeline.py', arguments)
    print(f'Completed {mode} pipeline for {len(list(alignment.glob("*.json")))} scenes in {args.output_dir}')


if __name__ == '__main__':
    main()
