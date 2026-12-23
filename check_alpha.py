"""Inspect learned mask gates in a trusted checkpoint; no GPU is needed."""
import argparse
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', type=Path, required=True, help='Trusted network-snapshot-*.pkl')
    args = parser.parse_args(argv)
    network = args.network.expanduser().resolve()
    if not network.is_file():
        parser.error(f'Checkpoint does not exist: {network}')

    import torch
    import legacy

    print(f'Loading: {network}')
    with network.open('rb') as file:
        generator = legacy.load_network_pkl(file)['G_ema'].cpu()
    print('\nLearned mask-conditioning strengths')
    print('-----------------------------------')
    for idx in sorted(generator.synthesis.mask_inject_layers):
        alpha_param = getattr(generator.synthesis, f'mask_alpha_{idx}')
        print(f'L{idx:02d}: raw parameter = {alpha_param.item():8.4f} '
              f'alpha = {torch.sigmoid(alpha_param).item():.4f}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
