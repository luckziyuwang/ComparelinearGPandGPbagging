"""Run one paired experiment configuration as a Slurm array task"""

import os
import sys
from pathlib import Path

import numpy as np

from data import make_dataset
from experiment import (
	make_config,
	load_checkpoint,
	run_linear_experiment,
	run_bagging_experiment,
	save_checkpoint,
)


# Full experiment configuration
N = 20
SIGMA_LIST = [0.0, 0.5, 1.0, 2.0, 4.0]
M_LIST = [200, 500, 1000]
N_SEEDS = 20

C_SAMPLE = 2.0
MAX_ITER = 10 * N ** 2
TEST_SIZE = 2000
MSE_THRESH = 0.1
RNG_BASE = 42

OUTPUT_DIR = Path('results/full_experiment_v2')



def get_configuration(task_id: int) -> tuple[float, int, int]:
	"""Translate a Slurm array task ID into sigma, m, and seed."""

	total = len(SIGMA_LIST) * len(M_LIST) * N_SEEDS

	if not 0 <= task_id < total:
		raise ValueError(
			f'Task ID must be between 0 and {total - 1}, got {task_id}.'
		)

	seed = task_id % N_SEEDS
	m_index = (task_id // N_SEEDS) % len(M_LIST)
	sigma_index = task_id // (N_SEEDS * len(M_LIST))

	return SIGMA_LIST[sigma_index], M_LIST[m_index], seed



def run_task(task_id: int) -> None:
	"""Run both algorithms for one experiment configuration"""


	sigma, m, seed = get_configuration(task_id)

	filename = OUTPUT_DIR / f'config_{task_id:03d}.csv'
	filename.parent.mkdir(parents=True, exist_ok=True)

	config = make_config(
		n=N,
		sigma_list=[sigma],
		m_list=[m],
		n_seeds=1,
		c_sample=C_SAMPLE,
		max_iter=MAX_ITER,
		test_size=TEST_SIZE,
		mse_thresh=MSE_THRESH,
		rng_base=RNG_BASE + seed * 100,
	)

	# Preserve the original seed in the checkpoint configuration
	config['task_id'] = task_id
	config['seed'] = seed

	all_results, completed = load_checkpoint(str(filename), config)

	dataset_seed = RNG_BASE + seed * 100

	dataset = make_dataset(
		n=N,
		m=m,
		test_size=TEST_SIZE,
		sigma=sigma,
		seed=dataset_seed,
	)

	z = int(C_SAMPLE * N * np.log(N))

	print(
		f'Task {task_id}: n={N}, m={m}, '
		f'sigma={sigma}, seed={seed}',
		flush=True,
	)

	# Run Linear GP if it has not already completed
	key = ('Linear GP', N, m, float(sigma), seed)

	if key not in completed:
		print('Running Linear GP...', flush=True)

		row = run_linear_experiment(
			dataset=dataset,
			n=N,
			m=m,
			sigma=sigma,
			seed=seed,
			z=z,
			max_iter=MAX_ITER,
			mse_thresh=MSE_THRESH,
			rng_base=RNG_BASE,
		)

		save_checkpoint(row, str(filename))
		completed.add(key)

		print(
			f"Linear GP: MSE={row['test_mse']:.6f}, "
			f"runtime={row['runtime']:.2f}s",
			flush=True,
		)

	else:
		print('Skipping completed Linear GP.', flush=True)

	# Run GP Bagging if it has not already completed
	key = ('GP Bagging', N, m, float(sigma), seed)

	if key not in completed:
		print('Running GP Bagging...', flush=True)

		row = run_bagging_experiment(
			dataset=dataset,
			n=N,
			m=m,
			sigma=sigma,
			seed=seed,
			rng_base=RNG_BASE,
		)

		save_checkpoint(row, str(filename))
		completed.add(key)

		print(
			f"GP Bagging: MSE={row['test_mse']:.6f}, "
			f"runtime={row['runtime']:.2f}s",
			flush=True,
		)

	else:
		print('Skipping completed GP Bagging.', flush=True)

	print(f'Task {task_id} complete.', flush=True)



if __name__ == '__main__':
	if len(sys.argv) > 1:
		task_id = int(sys.argv[1])
	else:
		task_id = int(os.environ['SLURM_ARRAY_TASK_ID'])

	run_task(task_id)
