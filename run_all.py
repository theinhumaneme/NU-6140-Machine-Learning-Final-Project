"""Reproduce the HARTH comparison from the bundled recordings."""
import argparse
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--review', action='store_true',
                      help='Regenerate charts from archived metrics without training.')
    mode.add_argument('--repeat-validation', action='store_true',
                      help='Also rerun the validation grids. Final settings stay fixed.')
    args = parser.parse_args()
    start = perf_counter()
    import matplotlib
    matplotlib.use('Agg')
    from src.analysis import report

    if not args.review:
        from src.dataset import build
        from src.experiments import experiment

        print('[1/6] Preparing the 22 recordings', flush=True)
        build()
        for step, model in enumerate(['SVM', 'Baseline', 'RandomForest', 'DNN'], 2):
            print(f'[{step}/6] Training {model}', flush=True)
            experiment(model, repeat_validation=args.repeat_validation)
        print('[6/6] Comparing results and generating charts', flush=True)
    report(archived=args.review)
    target = Path(__file__).resolve().parent / 'work'
    print(f'Finished in {perf_counter()-start:.1f} seconds. Charts saved in {target / "figures"}')
    if not args.review:
        print(f'Overall scores saved in {target / "final_overall_metrics.csv"}')


if __name__ == '__main__':
    main()
