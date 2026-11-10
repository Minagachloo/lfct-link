import argparse
import importlib

from lfct_link.common import load_config

STEPS = {
    'lineage': 'lfct_link.preprocessing.lineage',
    'ground_truth': 'lfct_link.preprocessing.ground_truth',
    'patches': 'lfct_link.preprocessing.patches',
    'train': 'lfct_link.training.train',
    'lap_data': 'lfct_link.linking.lap_data',
    'link': 'lfct_link.linking.approaches',
    'comparison': 'lfct_link.linking.comparison',
}
OUTPUT_FOLDER = {'class': 'classification', 'angle': 'angle'}


def run_link(cfg, overwrite):
    importlib.import_module('lfct_link.linking.approaches.distance_lap').run(cfg, overwrite=overwrite)
    for output in cfg['training']['outputs']:
        for approach in cfg['linking']['approaches']:
            print(f'\n--- {output} / {approach} ---')
            module = f'lfct_link.linking.approaches.{OUTPUT_FOLDER[output]}.{approach}'
            importlib.import_module(module).run(cfg, overwrite=overwrite)


def main():
    parser = argparse.ArgumentParser(description='LFCT: data preparation, training and linking')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--steps', nargs='+', default=['lineage', 'ground_truth', 'patches'], choices=list(STEPS))
    parser.add_argument('--overwrite', action='store_true', help='redo work that already has output')
    args = parser.parse_args()

    cfg = load_config(args.config)

    for name in STEPS:
        if name in args.steps:
            print(f'\n=== {name} ===')
            if name == 'link':
                run_link(cfg, args.overwrite)
            else:
                importlib.import_module(STEPS[name]).run(cfg, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
