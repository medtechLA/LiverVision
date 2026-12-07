"""One explicit command per reproduction stage; model imports remain lazy."""
import argparse
from pathlib import Path

from livervision.config import METHODS


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description='LiverVision paper reproduction')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['index','prepare','initialize','train-generator','evaluate-generator','masks','generate',
                 'prepare-segmentation','plan-segmentation','train-segmentation','reference','summarize']:
        command = commands.add_parser(name)
        if name in ('index','initialize','summarize'):
            command.add_argument('--dataset', choices=['dsad','ols'], required=True)
        elif name != 'initialize':
            command.add_argument('--manifest', type=Path, required=True)
        if name in ('index','prepare','initialize'):
            command.add_argument('--output', type=Path, required=True)
        if name not in ('index','prepare','initialize'):
            command.add_argument('--work', type=Path, required=True)
        if name not in ('index','prepare','initialize','summarize'):
            command.add_argument('--fold', type=int, choices=range(5), required=True)
        if name in ('initialize','train-generator','evaluate-generator','generate','reference'):
            command.add_argument('--weights', type=Path, required=True)
        if name in ('initialize','train-generator','evaluate-generator','generate'):
            command.add_argument('--method', choices=METHODS, required=True)
        if name in ('prepare-segmentation','plan-segmentation','train-segmentation'):
            command.add_argument('--condition', choices=['baseline',*METHODS], required=True)
        if name in ('initialize','train-generator','evaluate-generator','masks','generate',
                    'plan-segmentation','train-segmentation','reference'):
            command.add_argument('--config', type=Path)
        if name in ('evaluate-generator','generate'):
            command.add_argument('--checkpoint', type=Path)
        if name in ('train-generator','train-segmentation'):
            command.add_argument('--technical-updates', type=positive,
                help='Bounded infrastructure check; output is marked technical, never a paper result')
        if name == 'evaluate-generator':
            command.add_argument('--technical-cases', type=positive, help='Use A only, not the held-out C set')
        if name == 'index':
            command.add_argument('--root', type=Path, required=True)
            command.add_argument('--groups', type=Path, required=True, help='JSON array of five patient-ID groups')
        if name == 'initialize':
            command.add_argument('--source', type=Path)
        if name == 'masks':
            command.add_argument('--artifact', type=Path)
            command.add_argument('--new-masks', action='store_true', help='New A-only mask draw, not exact historical masks')
        if name == 'plan-segmentation':
            command.add_argument('--processes', type=positive, default=8)
            command.add_argument('--technical', action='store_true', help='Allow a small fixture plan instead of paper geometry')
    args = vars(parser.parse_args(argv))
    name = args.pop('command')
    if name == 'index':
        from livervision.data.prepare_data import index_sources
        from livervision.io import read_json
        args['groups'] = read_json(args['groups'])
        result = index_sources(**args)
    elif name == 'prepare':
        from livervision.data.prepare_data import prepare
        result = prepare(**args)
    elif name == 'masks':
        from livervision.masks.prepare_masks import prepare_masks
        result = prepare_masks(**args)
    elif name in ('initialize','train-generator','evaluate-generator','generate'):
        from livervision.generators import run_generators
        if name == 'train-generator':
            args['technical_steps'] = args.pop('technical_updates')
        function = {'initialize':run_generators.initialize,'train-generator':run_generators.train,
                    'evaluate-generator':run_generators.evaluate_generator,'generate':run_generators.generate_pool}[name]
        result = function(**args)
    elif name in ('prepare-segmentation','plan-segmentation'):
        from livervision.segmentation.prepare_nnunet import prepare_dataset, plan_dataset
        result = (prepare_dataset if name == 'prepare-segmentation' else plan_dataset)(**args)
    elif name == 'train-segmentation':
        from livervision.segmentation.train_nnunet import train
        result = train(**args)
    elif name == 'reference':
        from livervision.metrics.image import real_reference
        from livervision.config import generator_config
        from livervision.data.prepare_data import load_manifest
        from livervision.io import ExperimentPaths
        value = load_manifest(args['manifest'])
        run_config = generator_config(value['dataset'], args['fold'], args['weights'], config=args['config'])
        result = real_reference(args['manifest'], run_config, args['fold'],
            ExperimentPaths(args['work'],value['dataset']).base()/'real_reference'/f"fold_{args['fold']}")
    else:
        from livervision.results import summarize
        result = summarize(**args)
    if result is not None:
        print(result)


if __name__ == '__main__':
    main()
