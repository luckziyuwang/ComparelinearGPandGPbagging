# Comparing Linear GP and GP Bagging Under Additive Target Noise

This project compares Linear Genetic Programming (Linear GP) and GP Bagging under varying levels of additive Gaussian noise.

The experiments use synthetic datasets generated from a linear target function:

\[
f_{\mathrm{OPT}}(x) = \sum_{i=1}^{n} w_i x_i,
\]

where each target weight \(w_i\) is randomly selected from \(\{-1,+1\}\).

Gaussian noise is added to the training labels, while test labels remain clean. This allows both algorithms to be evaluated against the original target function.

## 1. Project Structure

The main project files are organized as follows:

| File | Purpose |
|---|---|
| `data.py` | Generates synthetic training and test datasets. |
| `gp_bagging.py` | Configures and runs the 2SEGP GP Bagging implementation. |
| `linear_gp.py` | Implements the Linear GP algorithm. |
| `experiment.py` | Runs experiments for both algorithms. |
| `run_array_task.py` | Runs an individual experiment configuration for a Slurm array task. |
| `analyze_results.py` | Combines experiment outputs and calculates summary statistics. |
| `inspect_results.py` | Examines individual experiment results and identifies unusual runs. |
| `diagnose_bagging.py` | Reproduces selected GP Bagging runs and investigates prediction errors. |
| `inspect_gp_api.py` | Inspects methods exposed by the 2SEGP implementation. |
| `results/` | Stores experiment outputs, combined results, and summary statistics. |
| `logs/` | Stores Slurm job output and error logs. |

## 2. Experimental Configuration

The full experiment uses the following parameters:

| Parameter | Values |
|---|---|
| Number of features (\(n\)) | 20 |
| Training examples (\(m\)) | 200, 500, 1000 |
| Noise standard deviation (\(\sigma\)) | 0, 0.5, 1, 2, 4 |
| Random seeds | 0–19 |
| Test examples | 2000 |
| Total configurations | 300 |
| Total algorithm runs | 600 |

Each configuration runs both Linear GP and GP Bagging.

### Linear GP

The Linear GP implementation uses:

- \(z = \lfloor 2n\ln(n)\rfloor\)
- Maximum iterations: \(10n^2\)
- MSE threshold: 0.1

### GP Bagging

GP Bagging uses the 2SEGP implementation with the following settings:

- Population size: 500
- Ensemble size: 50
- Maximum generations: 100
- Maximum tree size: 500
- Crossover rate: 0.5
- Mutation rate: 0.5
- Initial maximum tree height: 6
- Linear scaling: enabled
- Ephemeral random constants: enabled
- Error metric: MSE

The function set includes addition, subtraction, multiplication, protected division, logarithm, and protected square root.

## 3. Dataset Generation and Random Seeds

The dataset generator uses independent random-number streams for:

1. Target function weights
2. Training inputs
3. Test inputs
4. Gaussian noise

This ensures that changing the training size or noise level does not change the underlying target function or clean test set for a given seed.

The experiment uses the following seed calculations:

```python
dataset_seed = rng_base + seed * 100

linear_seed = rng_base + seed * 100 + 1_000_000

bagging_seed = rng_base + seed * 100 + 2_000_000
```

The default `rng_base` is 42.

This setup makes experiment configurations reproducible and allows fair comparisons between training sizes and noise levels.

## 4. Running Experiments on Sooner

The experiments are designed to run on the University of Oklahoma's Sooner HPC system.

### Environment Setup

Load the Python module and activate the project environment:

```bash
module purge
module load Python/3.13.5-GCCcore-14.3.0
source .venv/bin/activate
```

### Submitting the Full Experiment

The full experiment is submitted as a Slurm job array:

```bash
sbatch full_experiment.sh
```

The array contains 300 tasks, one for each combination of training size, noise level, and random seed.

The job array is configured to run up to 10 tasks concurrently.

Each task:

1. Generates its corresponding dataset.
2. Runs Linear GP.
3. Runs GP Bagging.
4. Saves the results to an individual CSV file.

Individual results are saved under:

```text
results/full_experiment_v2/
```

Each configuration has its own CSV file, named using its configuration index.

### Monitoring Jobs

Check job status:

```bash
squeue -u "$USER"
```

View available partitions:

```bash
sinfo
```

Cancel a job:

```bash
scancel JOB_ID
```

View a job's output:

```bash
cat logs/JOB_NAME-JOB_ID_TASK_ID.out
```

## 5. Analyzing Experiment Results

After all experiment tasks finish, combine the individual result files and calculate summary statistics.

Run:

```bash
python analyze_results.py
```

The analysis produces two main files:

| File | Contents |
|---|---|
| `combined_results.csv` | Individual results from all algorithm runs. |
| `summary_results.csv` | Aggregated statistics grouped by algorithm, training size, and noise level. |

The summary includes metrics such as mean MSE, standard deviation, and other algorithm-specific measurements.

Individual results should be preserved so that unusual runs can be investigated later.

## 6. Inspecting Unusual Results

Because GP Bagging uses genetic programming, individual runs can produce unusually large prediction errors.

The mean MSE can be particularly sensitive to these extreme results.

### Inspecting Experiment Results

Run:

```bash
python inspect_results.py
```

This script helps identify unusually high-error configurations and individual random seeds responsible for them.

### Diagnosing GP Bagging Predictions

The diagnostic script reproduces selected GP Bagging configurations using the same dataset and algorithm seeds as the original experiment.

Run it on Sooner using a Slurm job:

```bash
sbatch run_diagnostics.sh
```

The script reports:

- Original and recomputed test MSE
- Prediction minimum and maximum
- Mean and standard deviation of predictions
- Number of non-finite predictions
- Absolute error percentiles
- Squared error percentiles
- Worst-performing test examples

This helps determine whether large MSE values are caused by a few extreme predictions or broadly poor model performance.

### Inspecting Individual GP Trees

The 2SEGP implementation exposes the trained ensemble through:

```python
ensemble = model.get_ensemble_elitists()
```

The `inspect_gp_api.py` script can be used to examine the implementation's available methods before developing additional diagnostics.

The goal of individual tree inspection is to identify whether particular trees are responsible for unusually large ensemble predictions.

## 7. Interpreting Results

Both mean and median MSE should be considered when evaluating GP Bagging.

- **Mean MSE:** Measures overall error but is sensitive to extreme predictions.
- **Median MSE:** Describes typical prediction performance and is less affected by outliers.
- **Standard deviation:** Shows variability across random seeds.

Large differences between mean and median MSE may indicate that a small number of runs produce catastrophic prediction errors.

These outcomes should not automatically be discarded. They should be investigated to determine whether they represent genuine algorithm behavior or implementation problems.

## 8. Reproducibility Notes

- Use the same Python environment and dependency versions when reproducing experiments.
- Preserve the individual CSV outputs.
- Use the original dataset and algorithm seed calculations when reproducing a configuration.
- Do not combine results from different dataset-generation versions.
- Run computationally expensive GP experiments and diagnostics through Slurm rather than directly on the login node.
- Keep diagnostic results separate from the original experiment results.

## 9. Research Objective

The primary objective is to compare how Linear GP and GP Bagging respond to increasing levels of additive Gaussian target noise.

The experiment evaluates both predictive accuracy and computational cost, while also investigating the stability of each algorithm across random seeds.

The results are intended to show not only how well each algorithm performs on average, but also how consistently it performs under increasingly noisy training conditions.