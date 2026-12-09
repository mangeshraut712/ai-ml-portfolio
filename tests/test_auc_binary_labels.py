"""ROC-AUC must not silently treat other labels as negative samples."""

import numpy as np
import pytest

from mlfs.metrics import roc_auc_score, roc_curve


@pytest.mark.parametrize("labels", [[0, 1, 2], [0, 1, -1], [0, 1, 0.5]])
def test_roc_rejects_nonbinary_labels(labels):
    with pytest.raises(ValueError, match="binary labels"):
        roc_curve(np.asarray(labels), np.asarray([0.1, 0.9, 0.5]))
    with pytest.raises(ValueError, match="binary labels"):
        roc_auc_score(np.asarray(labels), np.asarray([0.1, 0.9, 0.5]))
