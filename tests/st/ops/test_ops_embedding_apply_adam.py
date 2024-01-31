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
from tests.st.ops.test_ops_embedding_init_net import init_es_net_func


def embedding_apply_adam_func(
    var_handle,
    beta1_power,
    beta2_power,
    lr,
    beta1,
    beta2,
    epsilon,
    grad,
    keys,
    global_step,
    embedding_dim=0,
    mask_zero=False,
):
    return ops.auto_generate.embedding_apply_adam(
        var_handle,
        beta1_power,
        beta2_power,
        lr,
        beta1,
        beta2,
        epsilon,
        grad,
        keys,
        global_step,
        embedding_dim,
        mask_zero,
    )


@test_utils.run_with_cell
def embedding_apply_adam_forward_func(
    var_handle,
    beta1_power,
    beta2_power,
    lr,
    beta1,
    beta2,
    epsilon,
    grad,
    keys,
    global_step,
    embedding_dim=0,
    mask_zero=False,
):
    return embedding_apply_adam_func(
        var_handle,
        beta1_power,
        beta2_power,
        lr,
        beta1,
        beta2,
        epsilon,
        grad,
        keys,
        global_step,
        embedding_dim,
        mask_zero,
    )


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_embedding_apply_adam_forward(mode):
    """
    Feature: Ops
    Description: test op EmbeddingApplyAdam
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    init_es_net_func()
    var_handle = Tensor(1, ms.int32)
    beta1_power = Tensor(0.9, ms.float32)
    beta2_power = Tensor(0.9, ms.float32)
    lr = Tensor(0.1, ms.float32)
    beta1 = Tensor(0.99, ms.float32)
    beta2 = Tensor(0.999, ms.float32)
    epsilon = Tensor(1e-5, ms.float32)
    grad = Tensor([10, 2, 3, 4], ms.float32)
    keys = Tensor([10, 2], ms.int64)
    global_step = Tensor(1, ms.int64)
    embedding_dim = 2
    mask_zero = False
    output = embedding_apply_adam_forward_func(
        var_handle,
        beta1_power,
        beta2_power,
        lr,
        beta1,
        beta2,
        epsilon,
        grad,
        keys,
        global_step,
        embedding_dim,
        mask_zero,
    )
    print(output)
