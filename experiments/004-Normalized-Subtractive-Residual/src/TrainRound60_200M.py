"""Run the seed-5 Round 60 scaling comparison against the saved 200M controls."""
import argparse

import torch

import TrainRound60 as trainer
from Train200M import EVAL_EVERY, TRAIN_STEPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('benchmark', 'train'), default='train')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('This comparison requires the CUDA training setup.')
    steps = TRAIN_STEPS if args.mode == 'train' else 8
    trainer.SCALES['200M'] = trainer.Scale(width=1024, layers=15, heads=16, microbatch=8,
                                          steps=steps, eval_every=EVAL_EVERY)
    trainer.run_one('200M', 'round60', 5, args.mode, trainer.ROOT / 'results',
                    backend='eager', init='matched')


if __name__ == '__main__':
    main()
