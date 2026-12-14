import numpy as np

from src.augment import feature_groups, shuffle_augment


def test_feature_groups_link_blocks():
    g = feature_groups(n_features=3, n_blocks=2)
    assert [x.tolist() for x in g] == [[0, 3], [1, 4], [2, 5]]


def test_shuffle_augment_sizes_and_labels():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = np.array([1] * 10 + [0] * 90)
    Xa, ya = shuffle_augment(X, y, feature_groups(4, 1), pos_copies=3, neg_copies=1, seed=1)
    assert Xa.shape == (100 + 30 + 90, 4)
    assert (ya == 1).sum() == 10 + 30 and (ya == 0).sum() == 90 + 90
    np.testing.assert_array_equal(Xa[:100], X)                    # originals kept first, unchanged


def test_shuffle_stays_within_class_and_keeps_column_values():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    Xa, ya = shuffle_augment(X, y, feature_groups(2, 1), pos_copies=2, neg_copies=0, seed=3)
    new_pos = Xa[10:]
    for j in range(2):                                            # every new value comes from a positive row
        assert set(new_pos[:, j]) <= set(X[y == 1, j])
        assert sorted(new_pos[:3, j]) == sorted(X[y == 1, j])    # one copy = a permutation of the column


def test_grouped_columns_move_together():
    raw = np.arange(8, dtype=float)
    X = np.column_stack([raw, raw * 100])                         # column 1 is "the count of" column 0
    y = np.ones(8, dtype=int)
    Xa, _ = shuffle_augment(X, y, feature_groups(1, 2), pos_copies=3, neg_copies=0, seed=5)
    np.testing.assert_array_equal(Xa[:, 1], Xa[:, 0] * 100)      # pairs never broken
