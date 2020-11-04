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
"""Configure for explainer test."""

from unittest.mock import patch

import pytest
import numpy as np
import mindspore as ms
from mindspore.ops.operations import OneHot
from mindspore.ops.operations import Abs


def mock_one_hot(_, indices, depth, on, off):
    """Mock OneHot __call__ function."""
    shape = indices.shape
    weight_np = np.zeros(list(shape) + [depth])
    weight_np[np.arange(shape[0]), indices.asnumpy()] = 1
    return ms.Tensor(weight_np, ms.float32)


def mock_abs(_, x):
    """Mock abs __call__ function."""
    x_np = np.abs(x.asnumpy())
    return ms.Tensor(x_np, ms.float32)


@pytest.fixture(scope="session", autouse=True)
def mock_module():
    with patch.object(OneHot, "__call__", mock_one_hot), patch.object(Abs, "__call__", mock_abs) as fixture:
        yield fixture
