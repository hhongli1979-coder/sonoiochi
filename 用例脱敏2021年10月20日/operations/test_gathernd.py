from ..share.ops.primitive.gathernd_ops import GatherNdFactory
from ..share.meta import AnyNetFactory
from ..share.utils import allclose_nparray
from ..share.ops.primitive.gathernd_ops import GatherNd
import numpy as np
import pytest

'''
TEST_SUMMARY:GatherNd算子测试，input (5, 4), (2, 2, 1)
'''


def test_gathernd_input_5x4_2x2x1():
    fact = GatherNdFactory((5, 4), (2, 2, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (245520,), (256, 1)
'''


def test_gathernd_input_245520_256x1():
    fact = GatherNdFactory((245520,), (256, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (720, 4), (720, 1)
'''


def test_gathernd_input_720x4_720x1():
    fact = GatherNdFactory((720, 4), (720, 1))
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (5, 4), (2, 2, 1), float64
'''


# 忽略 Ascend 环境
def test_gathernd_input_5x4_2x2x1_float64():
    fact = GatherNdFactory((5, 4), (2, 2, 1), dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (2880, 4), (2000, 1)
'''


def test_gathernd_input_2880x4_2000x1():
    fact = GatherNdFactory((2880, 4), (2000, 1))
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (115200, 4), (2000, 1)
'''


def test_gathernd_input_115200x4_2000x1():
    fact = GatherNdFactory((115200, 4), (2000, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (46080, 4), (2000, 1)
'''


def test_gathernd_input_46080x4_2000x1():
    fact = GatherNdFactory((46080, 4), (2000, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (184320, 4), (2000, 1)
'''


def test_gathernd_input_184320x4_2000x1():
    fact = GatherNdFactory((184320, 4), (2000, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (8720, 5), (2000, 1)
'''


def test_gathernd_input_8720x5_2000x1():
    fact = GatherNdFactory((8720, 5), (2000, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (2256, ), (128, 1)
'''


def test_gathernd_input_2256_128x1():
    fact = GatherNdFactory((2256,), (128, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (256, ), (128, 1)
'''


def test_gathernd_input_256_128x1():
    fact = GatherNdFactory((256,), (128, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (640, ), (512, 1)
'''


def test_gathernd_input_640_512x1():
    fact = GatherNdFactory((640,), (512, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (256, 4), (128, 1)
'''


def test_gathernd_input_256x4_128x1():
    fact = GatherNdFactory((256, 4), (128, 1))
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (2256, 4), (128, 1)
'''


def test_gathernd_input_2256x4_128x1():
    fact = GatherNdFactory((2256, 4), (128, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (640, 4), (512, 1)
'''


def test_gathernd_input_640x4_512x1():
    fact = GatherNdFactory((640, 4), (512, 1))
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (2256, 4), (512, 1)
'''


def test_gathernd_input_2256x4_512x1():
    fact = GatherNdFactory((2256, 4), (512, 1))
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:GatherNd算子测试，input (512, 5), (512, 1)
'''


def test_gathernd_input_512x5_512x1():
    fact = GatherNdFactory((512, 5), (512, 1))
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:gathernd算子测试，input data array
'''


def test_gathernd_abnormal_input_array():
    input_np = np.random.randn(256, ).astype(np.float16)
    indeices_input_np = np.random.randint(np.min((256,)), size=(128, 1)).astype(np.int32)
    net = GatherNd()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_np, indeices_input_np)


'''
TEST_SUMMARY:gathernd算子测试，input data list
'''


def test_gathernd_abnormal_input_list():
    input_np = [2.0, 3.1, 1.2]
    indeices_input_np = [1]
    net = GatherNd()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_np, indeices_input_np)


'''
TEST_SUMMARY:gathernd算子测试，input data tuple
'''


def test_gathernd_abnormal_input_tuple():
    input_np = (2.0, 3.1, 1.2)
    indeices_input_np = [1]
    net = GatherNd()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_np, indeices_input_np)


'''
TEST_SUMMARY:gathernd算子测试，output shape check
'''


def test_gathernd_normal_output_shape_check():
    fact = GatherNdFactory((512, 5), (512, 1))
    out = fact.forward_mindspore_impl()
    assert out.shape == (512, 1)[:-1] + (512, 5)[(512, 1)[-1]:]


'''
TEST_SUMMARY:gathernd算子测试，x_dtype Int32
'''


def test_gathernd_x_dtype_int32():
    fact = GatherNdFactory((512, 5), (512, 1), dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:gathernd算子测试，x_dtype Int64 ---> cast ---> Int32
'''


def test_gathernd_x_dtype_int64():
    fact = GatherNdFactory((512, 5), (512, 1), dtype=np.int64)
    ms_out = fact.forward_mindspore_impl()
    assert ms_out.dtype == np.int64
    std_out = fact.forward_tensorflow_impl()
    allclose_nparray(std_out, ms_out, 0.001, 0.001)

    std_grad = fact.grad_tensorflow_impl()
    ms_grad = fact.grad_mindspore_impl()
    ms_grad_len = len(ms_grad)
    for index in range(0, ms_grad_len):
        assert ms_grad[index].dtype == np.int64
    allclose_nparray(std_grad, ms_grad, 0.001, 0.001)
