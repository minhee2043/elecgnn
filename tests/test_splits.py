import numpy as np
import pandas as pd
import torch
from torch.utils.data import random_split

from elecgnn.train import original_kfold, original_lce_split, splits_from_column


def test_lce_split_matches_torch_random_split():
    n = 147
    trainval, test = random_split(range(n), [n - int(0.15 * n), int(0.15 * n)],
                                  generator=torch.Generator().manual_seed(42))  # fmt: skip
    splits, holdout = original_lce_split(n)
    assert sorted(holdout) == sorted(test.indices)
    cv_rows = np.concatenate([s.test for s in splits])
    assert sorted(cv_rows) == sorted(trainval.indices)


def test_kfold_partitions_rows():
    splits = original_kfold(20)
    assert sorted(np.concatenate([s.test for s in splits])) == list(range(20))


def test_splits_from_column_with_selected_test_fold():
    col = pd.Series([0, 1, 1, 0, 1], name="fold_ethers")
    (sp,) = splits_from_column(col, [0])
    assert list(sp.test) == [0, 3] and list(sp.train) == [1, 2, 4]


def test_original_split_names_reach_the_original_protocol():
    """--split original and the legacy --split thesis must not fall through to the fold-file branch."""
    from types import SimpleNamespace

    from elecgnn.cli import _splits

    class Table:
        def __init__(self, n):
            self.n, self.row_id = n, list(range(n))

        def __len__(self):
            return self.n

    for task, n in [("ioncon", 50), ("lce", 147)]:
        ref = original_lce_split(n) if task == "lce" else (original_kfold(n), None)
        for name in ("original", "thesis"):
            args = SimpleNamespace(split=name, task=task, folds_file=None, fold_col=None, test_folds=None)
            got = _splits(args, Table(n))
            assert [s.name for s in got[0]] == [s.name for s in ref[0]]
