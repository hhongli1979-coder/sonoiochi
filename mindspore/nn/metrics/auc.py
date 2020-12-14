# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""auc."""
import numpy as np


def auc(x, y, reorder=False):
    """
    Compute Area Under the Curve (AUC) using the trapezoidal rule. This is a general function, given points on a curve.
    For computing the area under the ROC-curve.

    Args:
        x (np.array): From the ROC curve(fpr), the shape is [n].
        y (np.array): From the ROC curve(tpr), the shape is [n].
        reorder (boolean): If True, assume that the curve is ascending in the case of ties, as for an ROC curve.
                           If the curve is non-ascending, the result will be wrong. Default: False.

    Returns:
        area (float): Compute result.

    Examples:
        >>> import numpy as np
        >>> from mindspore.nn.metrics.auc import auc
        >>> from mindspore.nn.metrics import ROC, auc
        >>> y_pred = np.array([[3, 0, 1], [1, 3, 0], [1, 0, 2]])
        >>> y = np.array([[0, 2, 1], [1, 2, 1], [0, 0, 1]])
        >>> metric = ROC(pos_label=2)
        >>> metric.clear()
        >>> metric.update(y_pred, y)
        >>> fpr, tpr, thre = metric.eval()
        >>> output = auc(fpr, tpr)
        >>> print(output)
        0.5357142857142857
    """
    if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
        raise TypeError('The inputs must be np.ndarray, but got {}, {}'.format(type(x), type(y)))
    check_consistent_length(x, y)
    x = column_or_1d(x)
    y = column_or_1d(y)

    if x.shape[0] < 2:
        raise ValueError('At least 2 points are needed to compute area under curve, but x.shape = %s' % x.shape)

    direction = 1
    if reorder:
        order = np.lexsort((y, x))
        x, y = x[order], y[order]
    else:
        dx = np.diff(x)
        if np.any(dx < 0):
            if np.all(dx <= 0):
                direction = -1
            else:
                raise ValueError("Reordering is not turned on, and the x array is not increasing: %s" % x)

    area = direction * np.trapz(y, x)
    if isinstance(area, np.memmap):
        area = area.dtype.type(area)
    return area


def column_or_1d(y):
    """
     Ravel column or 1d numpy array, else raises an error.
    """
    shape = np.shape(y)
    if len(shape) == 1:
        return np.ravel(y)
    if len(shape) == 2 and shape[1] == 1:
        return np.ravel(y)

    raise ValueError("bad input shape {0}".format(shape))


def _num_samples(x):
    """Return number of samples in array-like x."""
    if hasattr(x, 'fit') and callable(x.fit):
        raise TypeError('Expected sequence or array-like, got estimator %s' % x)
    if not hasattr(x, '__len__') and not hasattr(x, 'shape'):
        if hasattr(x, '__array__'):
            x = np.asarray(x)
        else:
            raise TypeError("Expected sequence or array-like, got %s" % type(x))
    if hasattr(x, 'shape'):
        if x.ndim == 0:
            raise TypeError("Singleton array %r cannot be considered a valid collection." % x)
        res = x.shape[0]
    else:
        res = x.size

    return res


def check_consistent_length(*arrays):
    r"""
    Check that all arrays have consistent first dimensions. Checks whether all objects in arrays have the same shape
    or length.

    Args:
        - **(*arrays)** - (Union[tuple, list]): list or tuple of input objects.Objects that will be checked for
            consistent length.
    """

    lengths = [_num_samples(X) for X in arrays if X is not None]
    uniques = np.unique(lengths)
    if len(uniques) > 1:
        raise ValueError("Found input variables with inconsistent numbers of samples: %r" % [int(l) for l in lengths])
