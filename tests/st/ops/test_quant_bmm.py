import os
import sys
import numpy as np
import pytest
from mindspore import Profiler

import mindspore as ms
from mindspore import context
from mindspore.ops.auto_generate import QuantBatchMatmul
from mindspore.common.np_dtype import bfloat16
import mindspore.communication.management as D
from mindspore.context import ParallelMode
from mindspore.parallel import set_algo_parameters
from st_utils import custom_compare


np.set_printoptions(precision=2, suppress=True, linewidth=200)

def process_deq_scale(deq_scale) -> np.ndarray:
    new_deq_scale = np.frombuffer(deq_scale.tobytes(), dtype=np.uint32)
    return new_deq_scale.astype(np.int64)


def np_qbmm_compute(a, b, tmp, bias=None):
    c = np.dot(a.astype(np.float32), b.astype(np.float32)).astype(np.int32)
    if bias is not None:
        c = c + bias
    c = c.astype(np.float32) * tmp
    c = c.astype(np.float16)
    return c


class Qbmm(ms.nn.Cell):
    def __init__(self, weight, scale, bias, ta, tb, dst_dtype):
        super().__init__()
        self.dbmm = QuantBatchMatmul(transpose_x1=ta,
                                     transpose_x2=tb,
                                     dtype=dst_dtype)
        self.weight = ms.Parameter(weight, requires_grad=False)
        self.scale = ms.Parameter(scale, requires_grad=False)
        if len(bias):
            self.bias = ms.Parameter(bias, requires_grad=False)
        else:
            self.bias = None

    def construct(self, x):
        return self.dbmm(x, self.weight, self.scale, None, self.bias)


class QbmmAdd(ms.nn.Cell):
    def __init__(self, weight, scale, bias, ta, tb, dst_dtype):
        super().__init__()
        self.dbmm = QuantBatchMatmul(transpose_x1=ta,
                                     transpose_x2=tb,
                                     dtype=dst_dtype)
        self.add = ms.ops.Add()
        self.weight = ms.Parameter(weight, requires_grad=False)
        self.scale = ms.Parameter(scale, requires_grad=False)
        self.bias = ms.Parameter(bias, requires_grad=False)

    def construct(self, x):
        return self.add(self.dbmm(x, self.weight, self.scale, None, None), self.bias)


class QbmmAddParallel(ms.nn.Cell):
    def __init__(self, weight, scale, bias, ta, tb, dst_dtype):
        super().__init__()
        self.dbmm = QuantBatchMatmul(transpose_x1=ta,
                                     transpose_x2=tb,
                                     dtype=dst_dtype)
        self.add = ms.ops.Add()
        self.weight = ms.Parameter(weight, requires_grad=False)
        self.scale = ms.Parameter(scale, requires_grad=False)
        self.bias = ms.Parameter(bias, requires_grad=False)

    def shard(self, tp):
        self.dbmm.shard(in_strategy=((1, tp), (tp, 1), (1,)))
        self.add.shard(((1, 1), (1,)))

    def construct(self, x):
        return self.add(self.dbmm(x, self.weight, self.scale, None, None), self.bias)


def qbmm(m, k, n, batch_m=0, trans_a=False, trans_b=False, dst_dtype=ms.float16,
        with_outer_add=False, bias_none=False, parallel_mode=False, profiling=False, net_phase="increment"):
    os.environ['USE_LLM_CUSTOM_MATMUL'] = "off"
    os.environ['INTERNAL_PRINT_TILING'] = "on"
    # os.environ["MS_DISABLE_INTERNAL_KERNELS_LIST"] = "QuantBatchMatmul"
    # os.environ["MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST"] = "QbmmAdd"
    # os.environ["MS_INTERNAL_ENABLE_CUSTOM_KERNEL_LIST"] = "MatMulElemwise,QbmmAllReduceAdd,QbmmAdd"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})
    context.set_context(save_graphs=True, save_graphs_path="./quant_graph")

    if parallel_mode:
        D.init()
        context.set_auto_parallel_context(parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL, gradients_mean=False, full_batch=True, 
                                  strategy_ckpt_save_file="strategy.ckpt")
        set_algo_parameters(elementwise_op_strategy_follow=True)

    a_shape = (m, k)
    if batch_m != 0:
        a_shape = (batch_m, m, k)
    # 在多卡并行的场景里，要控制随机种子以防多卡numpy生成不一致
    seed = 0
    np.random.seed(seed)
    a = np.random.uniform(-20, 20, size=a_shape).astype(np.int8)
    np.random.seed(seed)
    b = np.random.uniform(-20, 20, size=(k, n)).astype(np.int8)
    np.random.seed(seed)
    bias = np.random.randint(-10, 10, (n)).astype(np.int32)
    np.random.seed(seed)
    tmp = np.random.rand(n).astype(np.float32) / 1000
    scale = process_deq_scale(tmp)
    bias_fp16 = bias * tmp
    if bias_none:
        bias = None

    # When the output is bf16, currently only support scale of float32 type.
    if dst_dtype == ms.bfloat16:
        scale_ms = ms.Tensor(tmp, ms.float32)
        limit = 0.03
    else:
        limit = 0.002
        scale_ms = ms.Tensor(scale, ms.int64)

    expect_np = np_qbmm_compute(a, b, tmp, bias)

    if trans_a:
        a = np.transpose(a, (1, 0))
    if trans_b:
        b = np.transpose(b, (1, 0))

    a_ms = ms.Tensor(a, ms.int8)
    b_ms = ms.Tensor(b, ms.int8)

    net = None
    if not with_outer_add:
        if not bias_none:
            bias_ms = ms.Tensor(bias, ms.int32)
        else:
            bias_ms = []
        net = Qbmm(b_ms, scale_ms, bias_ms, trans_a, trans_b, dst_dtype)
    elif parallel_mode:
        bias_ms = ms.Tensor(bias_fp16, ms.float16)
        net = QbmmAddParallel(b_ms, scale_ms, bias_ms, False, False, dst_dtype)
        net.shard(2)
    else:
        bias_ms = ms.Tensor(bias_fp16, ms.float16)
        net = QbmmAdd(b_ms, scale_ms, bias_ms, trans_a, trans_b, dst_dtype)

    net.phase = net_phase
    if profiling:
        for i in range(50):
            output = net(a_ms)
        return

    output = net(a_ms)
    output_np = output.asnumpy()
    res = custom_compare(expect_np, output_np, ms.float16)
    assert res, "matmul compare fail."


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('m', [1, 256, 1024])
@pytest.mark.env_onecard
def test_qbmm_add_m_4096_4096_False_True_NZ_INPUT(m):
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(m, 4096, 4096, trans_a=False, trans_b=True, with_outer_add=True, net_phase="prefill")

@pytest.mark.level0
@pytest.mark.platform_arm_ascend310p_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('m', [1, 32, 256, 512, 1024, 4096])
@pytest.mark.env_onecard
def test_qbmm_add_m_4096_4096_False_True_ND_INPUT(m):
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(m, 2048, 2048, trans_a=False, trans_b=True, with_outer_add=True, net_phase="increment")


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('input_shape', [(128, 2560, 5120),
                                         (16, 11264, 6912), (16, 6912, 11264)])
@pytest.mark.env_onecard
def test_qbmm_add_False_True_ND_INPUT(input_shape):
    """
    Feature: testqbmm operator in graph mode
    Description: testqbmm.
    Expectation: the result is correct
    """
    m, k, n = input_shape
    qbmm(m, k, n, trans_a=False, trans_b=True, with_outer_add=True, net_phase="increment")

@pytest.mark.level0
@pytest.mark.platform_arm_ascend310p_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('input_shape', [(128, 5120, 10240),
                                         (1024, 5632, 3456), (1024, 3456, 11264)])
@pytest.mark.env_onecard
def test_qbmm_add_False_True_NZ_INPUT(input_shape):
    """
    Feature: testqbmm operator in graph mode
    Description: testqbmm.
    Expectation: the result is correct
    """
    m, k, n = input_shape
    qbmm(m, k, n, trans_a=False, trans_b=True, with_outer_add=True, net_phase="prefill")

@pytest.mark.level0
@pytest.mark.platform_arm_ascend310p_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('input_shape', [(128, 1234, 2234),
                                         (1024, 2234, 1234), (1024, 2234, 5234)])
@pytest.mark.env_onecard
def test_qbmm_add_False_True_NZ_INPUT_unaligned_k_n(input_shape):
    """
    Feature: testqbmm operator in graph mode
    Description: testqbmm.
    Expectation: the result is correct
    """
    m, k, n = input_shape
    qbmm(m, k, n, trans_a=False, trans_b=True, with_outer_add=True, net_phase="prefill")

@pytest.mark.level0
@pytest.mark.platform_arm_ascend310p_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('input_shape', [(128, 1024, 2234),
                                         (1024, 2048, 1234), (1024, 2048, 5234)])
@pytest.mark.env_onecard
def test_qbmm_add_False_True_ND_INPUT_unaligned_n(input_shape):
    """
    Feature: testqbmm operator in graph mode
    Description: testqbmm.
    Expectation: the result is correct
    """
    m, k, n = input_shape
    qbmm(m, k, n, trans_a=False, trans_b=True, with_outer_add=True, net_phase="increment")

@pytest.mark.level0
@pytest.mark.platform_arm_ascend310p_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('batch_size', [0, 3, 500, 2000])
@pytest.mark.env_onecard
def test_qbmm_16_250_10_False_True_NZ_INPUT_unaligned_k_n_batch_size(batch_size):
    """
    Feature: testqbmm operator in graph mode
    Description: testqbmm.
    Expectation: the result is correct
    """
    qbmm(16, 250, 10, trans_a=False, trans_b=True, batch_m=batch_size, bias_none=True, net_phase="prefill")
 
@pytest.mark.level0
@pytest.mark.platform_arm_ascend310p_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize('batch_size', [0, 3, 500, 2000])
@pytest.mark.env_onecard
def test_qbmm_16_256_10_False_True_ND_INPUT_unaligned_n_batch_size(batch_size):
    """
    Feature: testqbmm operator in graph mode
    Description: testqbmm.
    Expectation: the result is correct
    """
    qbmm(16, 256, 10, trans_a=False, trans_b=True, batch_m=batch_size, bias_none=True, net_phase="increment")

@pytest.mark.level0
@pytest.mark.platform_arm_ascend310p_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_matmul_add_32_32_32_False_True_ND_INPUT():
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(16, 32, 64, trans_a=False, trans_b=True, with_outer_add=True, net_phase="increment")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
def test_matmul_add_32_32_32_False_True_NZ_INPUT():
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(16, 64, 128, trans_a=False, trans_b=True, with_outer_add=True, net_phase="prefill")


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
def test_qbmm_16_32_64_False_True_bias_none_ND_INPUT():
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(16, 32, 64, trans_a=False, trans_b=True, bias_none=True, net_phase="increment")

@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_qbmm_16_32_64_False_True_bias_none_NZ_INPUT():
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(16, 64, 128, trans_a=False, trans_b=True, bias_none=True, net_phase="prefill")


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_qbmm_16_16_32_64_False_True_ND_INPUT():
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(m=16, k=32, n=64, batch_m=3, trans_a=False, trans_b=True, bias_none=True, net_phase="increment")

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
def test_qbmm_16_16_32_64_False_True_NZ_INPUT():
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(m=16, k=64, n=128, batch_m=3, trans_a=False, trans_b=True, bias_none=True, net_phase="prefill")


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.parametrize('m', [1, 512, 1024])
@pytest.mark.env_onecard
def test_qbmm_m_4096_4096_False_True_bf16(m):
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    qbmm(m, 4096, 4096, trans_a=False, trans_b=True, dst_dtype=ms.bfloat16)


@pytest.mark.level2
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize('m', [1, 16, 48, 128])
@pytest.mark.env_onecard
def test_qbmm_increment_prof(m):
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    prof_flag = True
    context.set_context(device_target="Ascend", jit_config={"jit_level": "O0", "infer_boost": "on"})
    profiler = Profiler(start_profile=False, output_path="profiler")
    profiler.start()
    qbmm(m, 4096, 3072, trans_a=False, trans_b=True, profiling=prof_flag, net_phase="increment")
    qbmm(m, 2048, 4096, trans_a=False, trans_b=True, profiling=prof_flag, net_phase="increment")
    qbmm(m, 4096, 16512, trans_a=False, trans_b=True, profiling=prof_flag, net_phase="increment")
    profiler.stop()
    profiler.analyse()


@pytest.mark.level2
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
def test_qbmm_prefill_prof():
    """
    Feature: test qbmm operator in graph mode
    Description: test qbmm.
    Expectation: the result is correct
    """
    prof_flag = True
    context.set_context(device_target="Ascend", jit_config={"jit_level": "O0", "infer_boost": "on"})
    profiler = Profiler(start_profile=False, output_path="profiler")
    profiler.start()
    qbmm(1024, 4096, 3072, trans_a=False, trans_b=True, profiling=prof_flag, net_phase="prefill")
    qbmm(1024, 2048, 4096, trans_a=False, trans_b=True, profiling=prof_flag, net_phase="prefill")
    qbmm(1024, 4096, 16512, trans_a=False, trans_b=True, profiling=prof_flag, net_phase="prefill")
    profiler.stop()
    profiler.analyse()

if __name__ == "__main__":
    profiler = Profiler(start_profile=False, output_path="profiler")
    profiler.start()
    m = int(sys.argv[1])
    k = int(sys.argv[2])
    n = int(sys.argv[3])
    ta = bool(int(sys.argv[4]))
    tb = bool(int(sys.argv[5]))
    prof = bool(int(sys.argv[6]))
    qbmm(m, k, n, trans_a=ta, trans_b=tb, profiling=prof)
    # qbmm(m, k, n, trans_a=ta, trans_b=tb, with_outer_add=True, profiling=prof)
    profiler.stop()
    profiler.analyse()

    # used in parallel
    # ASCEND_RT_VISIBLE_DEVICES=0,1 msrun --worker_num=2 --local_worker_num=2 --master_port=8111 --join=True --log_dir=msrun_log --cluster_time_out=300 python  test/st/test_quant_bmm.py
    # qbmm(64, 64, 64, trans_a=False, trans_b=False, with_outer_add=True, parallel_mode=True)