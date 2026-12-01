
import pandas as pd

results = pd.read_csv(
    'results/full_experiment_v2/combined_results.csv'
)

gp = results[results['algorithm'] == 'GP Bagging'].copy()

# Show median, maximum, and minimum in addition to mean.
summary = (
    gp.groupby(['m', 'sigma'])['test_mse']
    .agg(['mean', 'median', 'std', 'min', 'max'])
    .reset_index()
)

print('GP Bagging error distribution:')
print(summary.to_string(index=False))

# Display the 15 worst individual runs.
print('\n15 worst GP Bagging runs:')

worst = gp.nlargest(15, 'test_mse')[
    ['m', 'sigma', 'seed', 'test_mse', 'runtime', 'n_nodes']
]

print(worst.to_string(index=False))
