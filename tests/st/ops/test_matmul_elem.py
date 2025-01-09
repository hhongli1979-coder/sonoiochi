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

import os
import sys
import numpy as np
import pytest
from mindspore import Profiler

import mindspore as ms
from mindspore import context
from mindspore.common.np_dtype import bfloat16


class MatMulCustom(ms.nn.Cell):
    def __init__(self, ta, tb):
        super().__init__()
        self.net = ms.ops.MatMul(ta, tb)

    def construct(self, i0, i1):
        return self.net(i0, i1)


class MatMulReluCustom(ms.nn.Cell):
    def __init__(self, ta, tb):
        super().__init__()
        self.net = ms.ops.MatMul(ta, tb)
        self.relu = ms.ops.ReLU()

    def construct(self, i0, i1):
        return self.relu(self.net(i0, i1))


class MatMulBiasaddCustom(ms.nn.Cell):
    def __init__(self, ta, tb):
        super().__init__()
        self.net = ms.ops.MatMul(ta, tb)
        self.bias = ms.ops.Add()

    def construct(self, i0, i1, i2):
        return self.bias(self.net(i0, i1), i2)


class MatMulGeluCustom(ms.nn.Cell):
    def __init__(self, ta, tb):
        super().__init__()
        self.net = ms.ops.MatMul(ta, tb)
        self.gelu = ms.ops.GeLU()

    def construct(self, i0, i1):
        return self.gelu(self.net(i0, i1))

class MatMulFastGeluCustom(ms.nn.Cell):
    def __init__(self, ta, tb):
        super().__init__()
        self.net = ms.ops.MatMul(ta, tb)
        self.fast_gelu = ms.ops.FastGeLU()

    def construct(self, i0, i1):
        return self.fast_gelu(self.net(i0, i1))


def compare(out, expect, dtype):
    if dtype == ms.float16:
        limit = 0.004
    elif dtype == ms.bfloat16:
        limit = 0.03

    out_flatten = out.flatten()
    expect_flatten = expect.flatten()

    err_cnt = 0
    size = len(out_flatten)
    err_cnt = np.sum((np.abs(out_flatten - expect_flatten) / np.abs(expect_flatten) > limit).astype(np.int32))
    limit_cnt = int(size * limit)
    if err_cnt > limit_cnt:
        print("[FAILED] err_cnt = ", err_cnt, "/", limit_cnt)
        return False
    else:
        print("[SUCCESS] err_cnt = ", err_cnt, "/", limit_cnt)
        return True


def matmul(m, k, n, trans_a=False, trans_b=False, mstype=ms.float16, profiling=False):
    if ms.float16 == mstype:
        np_type = np.float16
    elif ms.float32 == mstype:
        np_type = np.float32
    elif ms.bfloat16 == mstype:
        np_type = bfloat16
    if trans_a:
        i0_host = np.random.normal(0.0, 0.5, size=[k, m]).astype(np_type)
    else:
        i0_host = np.random.normal(0.0, 0.5, size=[m, k]).astype(np_type)

    if trans_b:
        i1_host = np.random.normal(0.0, 0.5, size=[n, k]).astype(np_type)
    else:
        i1_host = np.random.normal(0.0, 0.5, size=[k, n]).astype(np_type)

    i0_host_fp32 = i0_host.astype(np.float32)
    i1_host_fp32 = i1_host.astype(np.float32)

    if trans_a == False and trans_b == False:
        expect = np.matmul(i0_host_fp32, i1_host_fp32)
    elif trans_a == False and trans_b == True:
        expect = np.matmul(i0_host_fp32, i1_host_fp32.T)
    elif trans_a == True and trans_b == False:
        expect = np.matmul(i0_host_fp32.T, i1_host_fp32)
    elif trans_a == True and trans_b == True:
        expect = np.matmul(i0_host_fp32.T, i1_host_fp32.T)

    return i0_host_fp32, i1_host_fp32, expect, np_type


def gelu_np(x, dtype=np.float32):
    x = x.astype(np.float32)
    y = 0.5 * x * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x * x * x)))
    return y.astype(dtype)


def relu_np(x):
    return np.maximum(0, x)


def fast_gelu_np(x):
    abs_x = np.absolute(x)
    sub1 = np.subtract(x, abs_x)
    mul1 = np.multiply(sub1, 0.851)
    exp1 = np.exp(mul1)
    tmp1 = np.multiply(x, exp1)
    mul2 = np.multiply(abs_x, -1.702)
    exp2 = np.exp(mul2)
    tmp2 = np.add(exp2, 1.0)
    res = np.divide(tmp1, tmp2)
    return res


def matmul_biasadd(m, k, n, trans_a=False, trans_b=False, mstype=ms.float16, is_dyn=False, profiling=False):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True, save_graphs_path="./graph")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    i0_host_fp32, i1_host_fp32, expect, np_type = matmul(m, k, n, trans_a, trans_b, mstype, profiling)
    i2_host = np.ones([n,]).astype(np_type) * 100
    i2_host_fp32 = i2_host.astype(np.float32)
    expect = expect + i2_host_fp32
    print("numpy compute done")

    input1 = ms.Tensor(i0_host_fp32, mstype)
    input2 = ms.Tensor(i1_host_fp32, mstype)
    input3 = ms.Tensor(i2_host_fp32, mstype)

    net = MatMulBiasaddCustom(trans_a, trans_b)
    if is_dyn:
        input_dyn = ms.Tensor(shape=(None, None), dtype=mstype)
        input_1d_dyn = ms.Tensor(shape=(None), dtype=mstype)
        net.set_inputs(input_dyn, input_dyn, input_1d_dyn)

    if profiling:
        for i in range(50):
            output = net(input1, input2, input3)
        return

    output = net(input1, input2, input3)
    output_fp32 = output.astype(ms.float32)
    output_np = output_fp32.asnumpy()
    res = compare(expect, output_np, mstype)
    assert res, "matmul_biasadd compare fail."


def matmul_unary(m, k, n, trans_a=False, trans_b=False, mstype=ms.float16, elemtype="gelu", is_dyn=False, profiling=False):
    os.environ['MS_INTERNAL_ENABLE_CUSTOM_KERNEL_LIST'] = "MatMulElemwise"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True, save_graphs_path="./graph")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    i0_host_fp32, i1_host_fp32, expect, np_type = matmul(m, k, n, trans_a, trans_b, mstype, profiling)

    if elemtype == "gelu":
        expect = gelu_np(expect)
    elif elemtype == "relu":
        expect = relu_np(expect)
    elif elemtype == "fastgelu":
        expect = fast_gelu_np(expect)
    else:
        raise ValueError("unknown elemtype = {}".format(elemtype))
    print("numpy compute done")

    input1 = ms.Tensor(i0_host_fp32, mstype)
    input2 = ms.Tensor(i1_host_fp32, mstype)

    net = None
    if elemtype == "gelu":
        net = MatMulGeluCustom(trans_a, trans_b)
    elif elemtype == "relu":
        net = MatMulReluCustom(trans_a, trans_b)
    elif elemtype == "fastgelu":
        net = MatMulFastGeluCustom(trans_a, trans_b)
    else:
        raise ValueError("unknown elemtype = {}".format(elemtype))

    if is_dyn:
        input_dyn = ms.Tensor(shape=(None, None), dtype=mstype)
        net.set_inputs(input_dyn, input_dyn)

    if profiling:
        for i in range(50):
            output = net(input1, input2)
        return

    output = net(input1, input2)
    output_fp32 = output.astype(ms.float32)
    output_np = output_fp32.asnumpy()
    assert np.allclose(output_np, expect, 0.01, 0.01)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_matmul_biasadd_1024_1024_1024_False_False_float16():
    """
    Feature: test matmul_biasadd operator in graph mode
    Description: test matmul_biasadd.
    Expectation: the result is correct
    """
    matmul_biasadd(1024, 1024, 1024, trans_a=False, trans_b=False, mstype=ms.float16)


# @pytest.mark.level0
# def test_matmul_biasadd_1024_1024_1024_False_False_bfloat16():
#     """
#     Feature: test matmul_biasadd operator in graph mode
#     Description: test matmul_biasadd.
#     Expectation: the result is correct
#     """
#     matmul_biasadd(1024, 1024, 1024, trans_a=False, trans_b=False, mstype=ms.bfloat16)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_matmul_biasadd_1024_6912_11264_False_True_float16():
    """
    Feature: test matmul_biasadd operator in graph mode
    Description: test matmul_biasadd.
    Expectation: the result is correct
    """
    matmul_biasadd(128, 6912, 1024, trans_a=False, trans_b=True, mstype=ms.float16)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_matmul_biasadd_1024_11264_6912_False_True_float16():
    """
    Feature: test matmul_biasadd operator in graph mode
    Description: test matmul_biasadd.
    Expectation: the result is correct
    """
    matmul_biasadd(128, 1024, 6912, trans_a=False, trans_b=True, mstype=ms.float16)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('m', [1, 32, 256, 512, 1024, 4096])
@pytest.mark.env_onecard
def test_matmul_biasadd_m_4096_4096_False_True_float16(m):
    """
    Feature: test matmul_biasadd operator in graph mode
    Description: test matmul_biasadd.
    Expectation: the result is correct
    """
    matmul_biasadd(m, 1024, 1024, trans_a=False, trans_b=True, mstype=ms.float16)


# qianwen
# def test_matmul_biasadd_256_8192_3072_False_True_bfloat16():
#     """
#     Feature: test matmul_biasadd operator in graph mode
#     Description: test matmul_biasadd.
#     Expectation: the result is correct
#     """
#     matmul_biasadd(256, 8192, 3072, trans_a=False, trans_b=True, mstype=ms.bfloat16)

# def test_matmul_biasadd_256_8192_3072_False_True_bfloat16():
#     """
#     Feature: test matmul_biasadd operator in graph mode
#     Description: test matmul_biasadd.
#     Expectation: the result is correct
#     """
#     matmul_biasadd(256, 8192, 6144, trans_a=False, trans_b=True, mstype=ms.bfloat16)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.parametrize('elemtype', ["gelu"])
def test_matmul_unary_256_256_256_False_True_float16_gelu(elemtype):
    """
    Feature: test matmul_unary operator in graph mode
    Description: test matmul_unary.
    Expectation: the result is correct
    """
    matmul_unary(256, 256, 256, trans_a=False, trans_b=True, mstype=ms.float16, elemtype=elemtype)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('elemtype', ["fastgelu"])
def test_matmul_unary_256_256_256_False_True_float16(elemtype):
    """
    Feature: test matmul_unary operator in graph mode
    Description: test matmul_unary.
    Expectation: the result is correct
    """
    matmul_unary(256, 256, 256, trans_a=False, trans_b=True, mstype=ms.float16, elemtype=elemtype)

@pytest.mark.level0
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize("transa, transb, m", [(False, False, 256), (True, False, 512)])
def test_matmul_unary_float16_310P(transa, transb, m):
    """
    Feature: test matmul_unary operator in graph mode
    Description: test matmul_unary.
    Expectation: the result is correct
    """
    matmul_unary(m, m, m, trans_a=transa, trans_b=transb, mstype=ms.float16, elemtype="fastgelu")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
def test_matmul_biasadd_m_dyn_False_True_float16():
    """
    Feature: test matmul_biasadd operator in graph mode
    Description: test matmul_biasadd.
    Expectation: the result is correct
    """
    matmul_biasadd(1024, 256, 256, trans_a=False, trans_b=True, mstype=ms.float16, is_dyn=True)


if __name__ == "__main__":
    profiler = Profiler(start_profile=False, output_path="profiler")
    profiler.start()
    prof = False
    m = int(sys.argv[1])
    k = int(sys.argv[2])
    n = int(sys.argv[3])
    ta = bool(int(sys.argv[4]))
    tb = bool(int(sys.argv[5]))
    prof = bool(int(sys.argv[6]))
    matmul_biasadd(m, k, n, trans_a=ta, trans_b=tb, mstype=ms.float16)
    profiler.stop()
    profiler.analyse()
    exit()
