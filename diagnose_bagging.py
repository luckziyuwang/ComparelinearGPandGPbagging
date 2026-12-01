
"""Diagnose extreme GP Bagging results by inspecting predictions."""

import numpy as np

from data import make_dataset
from gp_bagging import run_gp_bagging


N = 20
TEST_SIZE = 2000
RNG_BASE = 42

# The four configurations with particularly large observed errors.
CASES = [
    (200, 1.0, 14),
    (200, 2.0, 12),
    (200, 4.0, 12),
    (200, 4.0, 8),
]


def diagnose(m: int, sigma: float, seed: int) -> None:
    """Reproduce one experiment and inspect its prediction errors."""

    dataset_seed = RNG_BASE + seed * 100
    bagging_seed = RNG_BASE + seed * 100 + 2_000_000

    print("\n" + "=" * 70)
    print(f"m={m}, sigma={sigma}, seed={seed}")
    print(f"Dataset seed: {dataset_seed}")
    print(f"Bagging seed: {bagging_seed}")
    print("=" * 70)

    dataset = make_dataset(
        n=N,
        m=m,
        test_size=TEST_SIZE,
        sigma=sigma,
        seed=dataset_seed,
    )

    result = run_gp_bagging(
        dataset=dataset,
        seed=bagging_seed,
    )

    predictions = np.asarray(result["predictions"]).flatten()
    targets = np.asarray(dataset.y_test).flatten()

    errors = predictions - targets
    finite_predictions = np.isfinite(predictions)
    finite_errors = np.isfinite(errors)

    print(f"\nOriginal test MSE: {result['final_mse']:.6g}")
    print(f"Recomputed test MSE: {np.mean(errors**2):.6g}")
    print(f"Runtime: {result['elapsed_time']:.2f} seconds")
    print(f"Ensemble nodes: {result['n_nodes']}")

    print("\n--- Prediction statistics ---")
    print(f"Non-finite predictions: {np.sum(~finite_predictions)}")
    print(f"Target min/max: {targets.min():.6g} / {targets.max():.6g}")
    print(f"Prediction min/max: {np.nanmin(predictions):.6g} / "
          f"{np.nanmax(predictions):.6g}")
    print(f"Mean prediction: {np.nanmean(predictions):.6g}")
    print(f"Prediction standard deviation: {np.nanstd(predictions):.6g}")
    print(f"Maximum absolute prediction: "
          f"{np.nanmax(np.abs(predictions)):.6g}")

    print("\n--- Error statistics ---")
    print(f"Non-finite errors: {np.sum(~finite_errors)}")

    if np.any(finite_errors):
        abs_errors = np.abs(errors[finite_errors])
        squared_errors = abs_errors**2

        print(f"Mean absolute error: {np.mean(abs_errors):.6g}")
        print(f"Maximum absolute error: {np.max(abs_errors):.6g}")

        print("\nAbsolute error percentiles:")
        for percentile in [50, 90, 99, 99.9, 100]:
            value = np.percentile(abs_errors, percentile)
            print(f"  {percentile:5.1f}%: {value:.6g}")

        print("\nSquared error percentiles:")
        for percentile in [50, 90, 99, 99.9, 100]:
            value = np.percentile(squared_errors, percentile)
            print(f"  {percentile:5.1f}%: {value:.6g}")

        print("\n--- Ten worst test examples ---")
        finite_indices = np.flatnonzero(finite_errors)
        worst_order = np.argsort(abs_errors)[-10:][::-1]

        print("Index       Target       Prediction       Absolute error")
        for position in worst_order:
            index = finite_indices[position]
            print(
                f"{index:5d}  "
                f"{targets[index]:12.5g}  "
                f"{predictions[index]:14.5g}  "
                f"{abs_errors[position]:14.5g}"
            )


if __name__ == "__main__":
    for m, sigma, seed in CASES:
        diagnose(m, sigma, seed)
