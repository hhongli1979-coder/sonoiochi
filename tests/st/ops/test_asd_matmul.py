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


def matmul(m, k, n, trans_a=False, trans_b=False, with_bias=False, mstype=ms.float16, profiling=False):
    os.environ['USE_LLM_CUSTOM_MATMUL'] = "off"
    os.environ['INTERNAL_PRINT_TILING'] = "on"
    os.environ["MS_DISABLE_INTERNAL_KERNELS_LIST"] = ""
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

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
    if with_bias:
        bias_host = i1_host.flatten()[:n]
        expect = expect + bias_host
    if with_bias:
        bias_host = i1_host.flatten()[:n]
        expect = expect + bias_host
    print("numpy compute done")

    input1 = ms.Tensor(i0_host_fp32, mstype)
    input2 = ms.Tensor(i1_host_fp32, mstype)

    net = MatMulCustom(trans_a, trans_b)

    if profiling:
        for i in range(50):
            output = net(input1, input2)
        return

    output = net(input1, input2)
    output_fp32 = output.astype(ms.float32)
    output_np = output_fp32.asnumpy()
    res = compare(expect, output_np, mstype)
    assert res, "matmul compare fail."

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('trans_b', [False, True])
@pytest.mark.parametrize('mstype', [ms.float16, ms.bfloat16])
@pytest.mark.env_onecard
def test_matmul_1024_1024_1024(trans_b, mstype):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    matmul(1024, 1024, 1024, trans_a=False, trans_b=trans_b, mstype=mstype)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('trans_b', [False, True])
@pytest.mark.env_onecard
def test_matmul_1024_1024_1024(trans_b):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    matmul(1024, 1024, 1024, trans_a=False, trans_b=trans_b)

if __name__ == "__main__":
    profiler = Profiler(start_profile=False, output_path="profiler")
    profiler.start()
    prof = True
    m = int(sys.argv[1])
    k = int(sys.argv[2])
    n = int(sys.argv[3])
    ta = bool(int(sys.argv[4]))
    tb = bool(int(sys.argv[5]))
    prof = bool(int(sys.argv[6]))
    matmul(m, k, n, trans_a=ta, trans_b=tb, mstype=ms.float16, profiling=prof)
    profiler.stop()
    profiler.analyse()
    exit()
