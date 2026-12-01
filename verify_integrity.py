import csv
from pathlib import Path

OUTPUT_DIR = Path('results/full_experiment_v2')

SIGMA_LIST = [0.0, 0.5, 1.0, 2.0, 4.0]
M_LIST = [200, 500, 1000]
N = 20
N_SEEDS = 20

expected_algorithms = {'Linear GP', 'GP Bagging'}
errors = []
total_rows = 0

for task_id in range(300):
	filename = OUTPUT_DIR / f'config_{task_id:03d}.csv'

	if not filename.exists():
		errors.append(f'Missing file: {filename}')
		continue

	seed = task_id % N_SEEDS
	m_index = (task_id // N_SEEDS) % len(M_LIST)
	sigma_index = task_id // (N_SEEDS * len(M_LIST))

	expected_m = M_LIST[m_index]
	expected_sigma = SIGMA_LIST[sigma_index]

	with filename.open(newline='') as file:
		rows = list(csv.DictReader(file))

	total_rows += len(rows)

	if len(rows) != 2:
		errors.append(
			f'{filename.name}: expected 2 rows, found {len(rows)}'
		)
		continue

	algorithms = {row['algorithm'] for row in rows}

	if algorithms != expected_algorithms:
		errors.append(
			f'{filename.name}: incorrect algorithms {algorithms}'
		)

	for row in rows:
		if (
			int(row['n']) != N
			or int(row['m']) != expected_m
			or float(row['sigma']) != expected_sigma
			or int(row['seed']) != seed
		):
			errors.append(
				f'{filename.name}: configuration mismatch in {row}'
			)

print(f'Total result rows: {total_rows}')

if errors:
	print(f'\nFound {len(errors)} issue(s):')
	for error in errors:
		print(error)
else:
	print('All 300 configurations passed!')
	print('All 600 algorithm results are present and correctly mapped.')
