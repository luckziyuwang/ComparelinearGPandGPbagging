from pathlib import Path

import pandas as pd

RESULTS_DIR = Path('results/full_experiment_v2')

# Load all individual experiment results
files = sorted(RESULTS_DIR.glob('config_*.csv'))

if len(files) != 300:
	raise ValueError(f'Expected 300 configuration files, found {len(files)}')

results = pd.concat(
	[pd.read_csv(file) for file in files],
	ignore_index=True,
)

# Convert numerical columns to numeric types
numeric_columns = [
	'n', 'm', 'sigma', 'seed', 'z', 'test_mse',
	'runtime', 'conv_iter', 'weight_hamming', 'n_nodes',
]

for column in numeric_columns:
	results[column] = pd.to_numeric(results[column], errors='coerce')

# Save the combined raw results
combined_file = RESULTS_DIR / 'combined_results.csv'
results.to_csv(combined_file, index=False)

# Summarize performance across the 20 random seeds
summary = (
	results.groupby(['algorithm', 'm', 'sigma'])
	.agg(
		mean_test_mse=('test_mse', 'mean'),
		std_test_mse=('test_mse', 'std'),
		mean_runtime=('runtime', 'mean'),
		std_runtime=('runtime', 'std'),
		mean_nodes=('n_nodes', 'mean'),
		std_nodes=('n_nodes', 'std'),
		mean_conv_iter=('conv_iter', 'mean'),
		recovery_rate=('recovered', 'mean'),
		seed_count=('seed', 'nunique'),
	)
	.reset_index()
)

summary_file = RESULTS_DIR / 'summary_results.csv'
summary.to_csv(summary_file, index=False)

print(f'Combined results saved to: {combined_file}')
print(f'Summary saved to: {summary_file}')
print(f'\nCombined rows: {len(results)}')
print(f'Sumary configurations: {len(summary)}')
print(f'\nSummary:')
print(summary.to_string(index=False))
