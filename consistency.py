import numpy as np
from data import make_dataset

# Same seed, different training sizes and noise levels.
small = make_dataset(n=20, m=200, test_size=2000, sigma=0.5, seed=42)
large = make_dataset(n=20, m=1000, test_size=2000, sigma=0.5, seed=42)
noisier = make_dataset(n=20, m=1000, test_size=2000, sigma=2.0, seed=42)

# Target function is identical.
np.testing.assert_array_equal(small.w_opt, large.w_opt)
np.testing.assert_array_equal(large.w_opt, noisier.w_opt)

# Smaller training dataset is a prefix of the larger one.
np.testing.assert_array_equal(small.X_train, large.X_train[:200])

# Test inputs and labels are identical across all three datasets.
np.testing.assert_array_equal(small.X_test, large.X_test)
np.testing.assert_array_equal(large.X_test, noisier.X_test)
np.testing.assert_array_equal(small.y_test, large.y_test)

# Clean training labels are also consistent.
np.testing.assert_array_equal(
    small.y_train,
    large.y_train[:200]
)

# Different noise levels use the same underlying noise samples.
noise_05 = (small.y_train - small.X_train @ small.w_opt) / 0.5
noise_20 = (noisier.y_train - noisier.X_train @ noisier.w_opt) / 2.0

np.testing.assert_allclose(noise_05, noise_20[:200])

print('All dataset consistency checks passed!')

