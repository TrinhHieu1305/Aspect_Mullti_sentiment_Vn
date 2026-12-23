"""Print reproducible training commands; --execute runs them sequentially."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys


EXPERIMENTS = {
    'B0_xlmr': ('xlm-roberta', 'off', False, 'baseline'),
    'B1_phobert': ('phobert', 'off', False, 'baseline'),
    'E1_normalize': ('phobert', 'rules_v3', False, 'baseline'),
    'E2_augment': ('phobert', 'off', True, 'baseline'),
    'E3_combined': ('phobert', 'rules_v3', True, 'baseline'),
    'T0_textcentric': ('phobert', 'off', False, 'text_centric'),
    'T1_full': ('phobert', 'rules_v3', True, 'text_centric'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--image-dir', required=True, type=Path)
    parser.add_argument('--phobert', required=True, type=Path)
    parser.add_argument('--xlmr', type=Path)
    parser.add_argument('--vncorenlp', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--experiments', nargs='+', choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Duplicate seeds')
    if 'B0_xlmr' in args.experiments and args.xlmr is None:
        parser.error('--xlmr is required for B0_xlmr')
    for name in args.experiments:
        encoder, normalization, augmentation, fusion = EXPERIMENTS[name]
        for seed in args.seeds:
            output = args.output_root.resolve() / name / f'seed-{seed}'
            command = [sys.executable, str(Path(__file__).with_name('run_multimodal_fcmf.py')),
                       '--data_dir', str(args.data_dir.resolve()), '--image_dir', str(args.image_dir.resolve()),
                       '--pretrained_model', str((args.xlmr if encoder == 'xlm-roberta' else args.phobert).resolve()),
                       '--vncorenlp_dir', str(args.vncorenlp.resolve()),
                       '--text_cache_dir', str(args.output_root.resolve() / 'text_cache'),
                       '--output_dir', str(output), '--text_encoder', encoder,
                       '--noise_normalization', normalization, '--fusion_mode', fusion,
                       '--num_imgs', '7', '--num_rois', '4', '--num_polarity', '4',
                       '--train_batch_size', '8', '--gradient_accumulation_steps', '8',
                       '--eval_batch_size', '1', '--num_train_epochs', str(args.epochs),
                       '--learning_rate', '3e-5', '--warmup_proportion', '0.1',
                       '--seed', str(seed), '--do_train', '--do_eval']
            if augmentation:
                command += ['--noise_augmentation', '--noise_probability', '0.3', '--noise_severity', '0.15']
            print(shlex.join(command), flush=True)
            if args.execute:
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.exists() and any(output.iterdir()):
                    raise FileExistsError(f'Refusing to overwrite {output}')
                with (output.parent / f'seed-{seed}.console.log').open('w', encoding='utf-8') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
