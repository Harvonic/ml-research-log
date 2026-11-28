"""One matched 200M pair using the same TinyStories pipeline as the smaller models."""
import argparse
import multiprocessing
from pathlib import Path

import torch

import Train


TRAIN_STEPS = 5120
EVAL_EVERY = 256


def run_variant(variant, seed, mode, output):
    if not torch.cuda.is_available():
        raise RuntimeError('The hour-per-variant 200M configuration requires a CUDA GPU.')
    steps = TRAIN_STEPS if mode == 'train' else 8
    Train.SCALES['200M'] = Train.Scale(width=1024, layers=15, heads=16, microbatch=8,
                                       steps=steps, eval_every=EVAL_EVERY)
    Train.run_one('200M', variant, seed, mode, output)


def main(variants=Train.VARIANTS, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--mode', choices=['benchmark', 'train'], default='train')
    parser.add_argument('--variant', nargs='+', choices=variants, default=variants)
    parser.add_argument('--seed', type=int, default=5)
    parser.add_argument('--output', type=Path, default=Train.ROOT / 'results')
    args = parser.parse_args()
    for variant in args.variant:
        process = multiprocessing.get_context('spawn').Process(
            target=run_variant, args=(variant, args.seed, args.mode, args.output))
        process.start()
        process.join()
        if process.exitcode:
            raise SystemExit(process.exitcode)


if __name__ == '__main__':
    main()
