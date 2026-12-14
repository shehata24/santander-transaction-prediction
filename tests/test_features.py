import numpy as np
import pandas as pd
import pytest

from src.features import count_encode, not_unique, reference_frame, uniqueness_flags

TRAIN = pd.DataFrame({"var_0": [1.0, 1.0, 2.0], "var_1": [7.0, 8.0, 9.0]})
TEST = pd.DataFrame({"var_0": [2.0, 3.0, 1.0], "var_1": [7.0, 7.0, 5.0]})
REAL = np.array([True, True, False])          # last test row is "synthetic"
F = ["var_0", "var_1"]


def test_counts_from_train_only():
    tr, te = count_encode(TRAIN, TEST, F, source="train")
    np.testing.assert_array_equal(tr[:, 0], [2, 2, 1])
    np.testing.assert_array_equal(te[:, 0], [1, 0, 2])      # 3.0 never seen in train -> 0
    np.testing.assert_array_equal(te[:, 1], [1, 1, 0])


def test_counts_from_train_plus_real_test_ignore_synthetic_rows():
    tr, te = count_encode(TRAIN, TEST, F, source="train+real_test", real_mask=REAL)
    # var_0 reference: 1,1,2 (train) + 2,3 (real test) ; the synthetic 1.0 is excluded
    np.testing.assert_array_equal(tr[:, 0], [2, 2, 2])
    np.testing.assert_array_equal(te[:, 0], [2, 1, 2])
    # var_1 reference: 7,8,9 + 7,7 -> 7 occurs 3 times
    np.testing.assert_array_equal(tr[:, 1], [3, 1, 1])


def test_counts_from_all_test_rows_include_synthetic():
    tr, _ = count_encode(TRAIN, TEST, F, source="train+test")
    np.testing.assert_array_equal(tr[:, 0], [3, 3, 2])      # synthetic 1.0 inflates the count


def test_reference_frame_validates_arguments():
    with pytest.raises(ValueError):
        reference_frame(TRAIN, TEST, F, source="train+real_test")
    with pytest.raises(ValueError):
        reference_frame(TRAIN, TEST, F, source="everything")


def test_not_unique_blanks_unique_values_only():
    raw = np.array([[1.5, 2.5], [3.5, 4.5]])
    counts = np.array([[1, 3], [2, 1]])
    out = not_unique(raw, counts)
    assert np.isnan(out[0, 0]) and np.isnan(out[1, 1])
    assert out[0, 1] == 2.5 and out[1, 0] == 3.5
    assert raw[0, 0] == 1.5                                  # input not modified


def test_uniqueness_flags_mark_count_one():
    np.testing.assert_array_equal(uniqueness_flags(np.array([[1, 2], [3, 1]])), [[1.0, 0.0], [0.0, 1.0]])
