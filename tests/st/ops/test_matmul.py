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
import mindspore as ms
from mindspore import Profiler
from mindspore import context
from mindspore.common.np_dtype import bfloat16
from st_utils import custom_compare

np.set_printoptions(precision=2, suppress=True, linewidth=200)

class MatMulCustom(ms.nn.Cell):
    def __init__(self, weight, ta, tb):
        super().__init__()
        self.net = ms.ops.MatMul(ta, tb)
        self.weight = ms.Parameter(weight, requires_grad=False)

    def construct(self, i0):
        return self.net(i0, self.weight)


def matmul(m, k, n, trans_a=False, trans_b=False, with_bias=False, mstype=ms.float16, profiling=False, net_phase="increment"):
    os.environ['USE_LLM_CUSTOM_MATMUL'] = "off"
    os.environ['INTERNAL_PRINT_TILING'] = "on"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=True, save_graphs_path="./mm_graph")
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

    net = MatMulCustom(input2, trans_a, trans_b)
    net.phase = net_phase # 设置成 "prefill" 或者 "increment"

    if profiling:
        for i in range(50):
            output = net(input1)
        return

    output = net(input1)
    output_fp32 = output.astype(ms.float32)
    output_np = output_fp32.asnumpy()
    res = custom_compare(expect, output_np, mstype)
    assert res, "matmul compare fail."


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('trans_b', [False, True])
@pytest.mark.parametrize('mstype', [ms.float16, ms.bfloat16])
@pytest.mark.env_onecard
def test_matmul_1024_1024_1024_nz_input(trans_b, mstype, request):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    if "platform_ascend310p" in request.config.getoption("-m") and mstype is ms.bfloat16:
        pytest.skip("Skipping ms.bfloat16 for 310p mark")
    matmul(1024, 1024, 1024, trans_a=False, trans_b=trans_b, mstype=mstype, net_phase="prefill")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('trans_b', [False, True])
@pytest.mark.parametrize('mstype', [ms.float16, ms.bfloat16])
@pytest.mark.env_onecard
def test_matmul_2048_2048_2048_nd_input(trans_b, mstype, request):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    if "platform_ascend310p" in request.config.getoption("-m") and mstype is ms.bfloat16:
        pytest.skip("Skipping ms.bfloat16 for 310p mark")
    matmul(2048, 2048, 2048, trans_a=False, trans_b=trans_b, mstype=mstype, net_phase="increment")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('trans_b', [False, True])
@pytest.mark.parametrize('mstype', [ms.float16, ms.bfloat16])
@pytest.mark.env_onecard
def test_matmul_1024_1234_1234_nz_input_unaligned_k_n(trans_b, mstype, request):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    if "platform_ascend310p" in request.config.getoption("-m") and mstype is ms.bfloat16:
        pytest.skip("Skipping ms.bfloat16 for 310p mark")
    matmul(1024, 1234, 1234, trans_a=False, trans_b=trans_b, mstype=mstype, net_phase="prefill")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('trans_b', [False, True])
@pytest.mark.parametrize('mstype', [ms.float16, ms.bfloat16])
@pytest.mark.env_onecard
def test_matmul_1024_2048_2234_nd_input_unaligned_n(trans_b, mstype, request):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    if "platform_ascend310p" in request.config.getoption("-m") and mstype is ms.bfloat16:
        pytest.skip("Skipping ms.bfloat16 for 310p mark")
    matmul(1024, 2048, 2234, trans_a=False, trans_b=trans_b, mstype=mstype, net_phase="increment")


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('m', [1, 256, 1024])
@pytest.mark.env_onecard
def test_matmul_m_4096_4096_False_True_float16_nz_input(m):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    matmul(m, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, net_phase="prefill")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('m', [1, 32, 1024])
@pytest.mark.env_onecard
def test_matmul_m_2048_2048_False_True_float16_nd_input(m):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    matmul(m, 2048, 2048, trans_a=False, trans_b=True, mstype=ms.float16, net_phase="increment")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('m', [1, 256, 1024])
@pytest.mark.env_onecard
def test_matmul_m_4096_4096_False_True_float16_nz_input_unaligned_k_n(m):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    matmul(m, 1234, 1234, trans_a=False, trans_b=True, mstype=ms.float16, net_phase="prefill")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('m', [1, 32, 1024])
@pytest.mark.env_onecard
def test_matmul_m_2048_2234_False_True_float16_nd_input_unaligned_n(m):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    matmul(m, 2048, 2234, trans_a=False, trans_b=True, mstype=ms.float16, net_phase="increment")


@pytest.mark.level2
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
def test_matmul_in_real_shape_increment():
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    prof_flag = False
    profiler = Profiler(start_profile=False, output_path="profiler")
    profiler.start()
    matmul(16, 2752, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(16, 32, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(16, 4096, 32, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(16, 4096, 8256, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(32, 2752, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(32, 32, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(32, 4096, 32, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(32, 4096, 8256, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(48, 2752, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(48, 32, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(48, 4096, 32, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(48, 4096, 8256, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(64, 2752, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(64, 32, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(64, 4096, 32, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(64, 4096, 8256, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    # matmul(1, 4096, 38108, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag) # precisioin error, unalign cases
    matmul(1, 2752, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(1, 32, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(1, 4096, 32, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(1, 4096, 8256, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    # matmul(128, 4096, 38108, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag) # precisioin error, unalign cases
    matmul(128, 2752, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(128, 32, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(128, 4096, 32, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    matmul(128, 4096, 8256, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag)
    profiler.stop()
    profiler.analyse()


@pytest.mark.level2
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize("prof_flag_str", [0, 1])
def test_matmul_in_real_shape_prefill(prof_flag_str):
    """
    Feature: test matmul operator in graph mode
    Description: test matmul.
    Expectation: the result is correct
    """
    prof_flag = bool(int(prof_flag_str))
    profiler = Profiler(start_profile=False, output_path="profiler")
    profiler.start()
    matmul(1024, 2752, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag, net_phase="prefill")
    matmul(1024, 32, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag, net_phase="prefill")
    matmul(1024, 4096, 32, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag, net_phase="prefill")
    matmul(1024, 4096, 8256, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag, net_phase="prefill")
    matmul(1024, 5504, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof_flag, net_phase="prefill")
    profiler.stop()
    profiler.analyse()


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
    matmul(m, k, n, trans_a=ta, trans_b=tb, mstype=ms.float16, profiling=prof, net_phase="prefill")
    profiler.stop()
    profiler.analyse()
    exit()

    # batch = 1
    # matmul(batch, 1024, 8192, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 3584, 8192, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 8192, 32000, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 8192, 3584, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)

    # batch = 16
    # matmul(batch, 1024, 8192, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 3584, 8192, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 8192, 32000, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 8192, 3584, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)

    # batch = 32
    # matmul(batch, 1024, 8192, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 3584, 8192, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 8192, 32000, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(batch, 8192, 3584, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)

    # matmul(1, 8192, 1280, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(16, 8192, 1280, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(32, 8192, 1280, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(256, 8192, 1280, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(512, 8192, 1280, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(1024, 8192, 1280, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(2048, 8192, 1280, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(4096, 8192, 1280, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)

    # # # matmul(1, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=True)


    # matmul(1, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(16, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(32, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(256, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(512, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(1024, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(2048, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(4096, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)

    # matmul(1, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(16, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(32, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(256, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(512, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(1024, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(2048, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(4096, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)


    # matmul(1, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(16, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(32, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(128, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(512, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(1024, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(2048, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(4096, 8192, 3584*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)

    # llama-7b
    # matmul(16, 11008, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(16, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(4096, 11008, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(4096, 4096, 4096, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)

    # matmul(16, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(4096, 4096, 4096 * 3, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)

    # matmul(16, 4096, 11008*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
    # matmul(4096, 4096, 11008*2, trans_a=False, trans_b=True, mstype=ms.float16, profiling=prof)
