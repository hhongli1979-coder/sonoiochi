# Copyright 2022 Huawei Technologies Co., Ltd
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
"""Test Tensor create functions."""
from mindspore.common.tensor_func import *
import numpy as np
import logging
from array import array
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_rand_like():
    """
    run the function of rand_like.
    """
    logger.info("run_rand_like")
    input_x = Tensor(np.array([[1, 2, 3, 9],[1, 2, 3, 9]]), mindspore.int8)
    output = rand_like(input_x, seed = 0)
    expect_res = np.array([[5.48813504e-01, 7.15189366e-01, 6.02763376e-01, 5.44883183e-01],[4.23654799e-01, 6.45894113e-01, 4.37587211e-01, 8.91773001e-01]]).astype(np.float64)
    assert np.allclose(output.asnumpy(), expect_res)


def run_randint_like():
    """
    run the function of randint_like.
    """
    logger.info("run_randint_like")
    input_x = Tensor(np.array([1., 2., 3., 4., 5.]), mindspore.float32)
    output = randint_like(input_x, 20, 100, seed = 0)
    expect_res = np.array([64, 67, 84, 87, 87])
    assert np.allclose(output.asnumpy(), expect_res)


def run_randn_like():
    """
    run the function of randn_like.
    """
    logger.info("run_randn_like")
    input_p = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), mindspore.int32)
    output = randn_like(input_p, seed = 0)
    expect_res = np.array([[1.76405239e+00, 4.00157213e-01, 9.78738010e-01, 2.24089313e+00, 1.86755800e+00],[-9.77277875e-01, 9.50088441e-01, -1.51357204e-01, -1.03218853e-01, 4.10598516e-01]])
    assert np.allclose(output.asnumpy(), expect_res)


def run_sparse_coo_tensor():
    """
    run the function of sparse_coo_tensor.
    """
    logger.info("run_sparse_coo_tensor")
    indices = Tensor([[0, 1], [1, 2]], dtype=mindspore.int32)
    values = Tensor([1, 2], dtype=mindspore.float32)
    shape = (3, 4)
    output = sparse_coo_tensor(indices, values, shape)
    out = output.values
    expect_res = np.array([1, 2])
    assert np.allclose(out.asnumpy(), expect_res)


def run_as_tensor():
    """
    run the function of as_tensor.
    """
    logger.info("run_as_tensor")
    input_data = np.array([1, 2, 3])
    ms_tensor = as_tensor(input_data)
    expect_res = np.array([1, 2, 3])
    assert np.allclose(ms_tensor.asnumpy(), expect_res)


def run_as_strided():
    """
    run the function of as_strided.
    """
    logger.info("run_as_strided")
    X = np.arange(9, dtype=np.int32).reshape(3,3)
    output = as_strided(X, (2, 2), (1, 1))
    expect_res = np.array([[0, 1],[1, 2]]).astype(np.int32)
    assert np.allclose(output.asnumpy(), expect_res)


def run_frombuffer():
    """
    run the function of frombuffer.
    """
    logger.info("run_frombuffer")
    input_array = array("d", [1, 2, 3, 4]) 
    output = frombuffer(input_array, mindspore.int32)
    expect_res = np.array([1, 2, 3, 4]).astype(np.int32)
    assert np.allclose(output.asnumpy(), expect_res)


def run_empty_strided():
    """
    run the function of empty_strided.
    """
    size = (3, 3)
    stride = (1, 3)
    output = empty_strided(size, stride)
    expect_res = np.zeros(3).astype(np.float64)
    assert np.allclose(output.asnumpy(), expect_res)


def run_randpermn():
    """
    run the function of randpermn.
    """
    n = 6
    output = randpermn(n)
    for i in [0, 1, 2, 3, 4, 5]:
        assert i in output
    assert output.shape == (6, )
    assert isinstance(output, Tensor)


if __name__ == "__main__":
    run_as_strided()
    run_as_tensor()
    run_empty_strided()
    run_frombuffer()
    run_rand_like()
    run_randint_like()
    run_randn_like()
    run_randpermn()
    run_sparse_coo_tensor()
