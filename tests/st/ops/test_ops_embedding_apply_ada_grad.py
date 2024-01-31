# Copyright 2024 Huawei Technologies Co., Ltd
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
import pytest
import numpy as np
from tests.st.dyn_shape_dev import test_utils

import mindspore as ms
from mindspore import Tensor, context
from mindspore import ops


def embedding_apply_ada_grad_func(
    var_handle, lr, grad, keys, global_step, embedding_dim=0
):
    return ops.auto_generate.embedding_apply_ada_grad(
        var_handle,
        lr,
        grad,
        keys,
        global_step,
        embedding_dim,
        _embedding_dim=embedding_dim,
        _max_key_num=2,
    )


@test_utils.run_with_cell
def embedding_apply_ada_grad_forward_func(
    var_handle, lr, grad, keys, global_step, embedding_dim
):
    return embedding_apply_ada_grad_func(
        var_handle, lr, grad, keys, global_step, embedding_dim
    )


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_embedding_apply_ada_grad_forward(mode):
    """
    Feature: Ops
    Description: test op EmbeddingApplyAdam
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    var_handle = Tensor(1, ms.int32)
    lr = Tensor(0.1, ms.float32)
    grad = Tensor([10, 2, 3, 4], ms.float32)
    keys = Tensor([10, 2], ms.int64)
    global_step = Tensor(1, ms.int64)
    embedding_dim = 2
    output = embedding_apply_ada_grad_forward_func(
        var_handle, lr, grad, keys, global_step, embedding_dim
    )
    print(output)
