import numpy as np
import pytest
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as op
from ..share.ops.primitive.scatternd_ops import ScatterNdFactory
from ..share.meta import AnyNetFactory

'''
TEST_SUMMARY:scatternd算子正向测试，input_shape:(256, 1), (256,), (245520,)
'''


def test_scatternd_input_256x1_256_245520():
    fact = ScatterNdFactory((256, 1), (256,), (245520,))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:scatternd算子正向测试，input_shape:(512, 1), (512, 4), (2256, 4)
'''


def test_scatternd_input_512x1_512x4_2256x4():
    fact = ScatterNdFactory((512, 1), (512, 4), (2256, 4))
    fact.loss = 0.002
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:scatternd算子正向测试，input_shape:(2, 1, 2), (2,1,3), (3,2,3,)
'''


def test_scatternd_input_2x1x2_2x1x3_3x2x3():
    fact = ScatterNdFactory((2, 1, 2), (2, 1, 3), (3, 2, 3,))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:scatternd算子正向测试，input_shape:(2, 1, 2, 3), (2,1,3,4), (3,2,3,4),dtype=np.float32
'''


def test_scatternd_input_2x1x2x3_2x1x3x4_3x2x3x4():
    fact = ScatterNdFactory((2, 1, 2, 3), (2, 1, 2, 4), (3, 2, 3, 4), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:scatternd算子正向测试，input_shape:(2, 1, 2, 3, 4), (2, 1, 2, 3, 2), (3,2,3,4,2)
'''


def test_scatternd_input_2x1x2x3x4_2x1x2x3x2_3x2x3x4x2():
    fact = ScatterNdFactory((2, 1, 2, 3, 4), (2, 1, 2, 3, 2), (3, 2, 3, 4, 2))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:scatternd算子正向测试，input_shape:(2, 1, 2, 3, 4,6), (2, 1, 2, 3, 4), (3,2,3,4,2,6),fp32
'''


def test_scatternd_input_2x1x2x3x4x6_2x1x2x3x4_2x2x3x4x2x6():
    fact = ScatterNdFactory((2, 1, 2, 3, 4, 6), (2, 1, 2, 3, 4), (3, 2, 3, 4, 2, 6),
                            dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:scatternd算子正向测试，input_shape:(2, 1, 2, 3, 4, 6,5), (2, 1, 2, 3, 4, 6,6, 5), (3,2,3,4,2,6, 5),fp32
'''


def test_scatternd_input_2x1x2x3x4x6x5_2x1x3x4x6x6x5_3x2x3x4x2x6x5():
    fact = ScatterNdFactory((2, 1, 2, 3, 4, 6, 5), (2, 1, 2, 3, 4, 6, 6, 5), (3, 2, 3, 4, 2, 6, 5),
                            dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:scatternd算子测试，update_shape == indices_shape[0]+1
'''


def test_scatternd_abnormal_input_256x1_257_245520():
    indices_input_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int32)
    update_input_np = np.random.randn(indices_input_np.shape[0] + 1).astype(np.float32)
    shape_input = (245520,)
    net = op.ScatterNd()
    fact = AnyNetFactory(net, shape_input)
    with pytest.raises(ValueError):
        fact(Tensor(indices_input_np), Tensor(update_input_np))


'''
TEST_SUMMARY:scatternd算子测试，shape_input = [245520,]
'''


def test_scatternd_abnormal_input_256x1_256_list_245520():
    fact = ScatterNdFactory((256, 1), (256,), [245520, ])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:scatternd算子测试，shape_input = (245520.0,)
'''


def test_scatternd_abnormal_input_256x1_256_float_245520():
    indices_input_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int32)
    update_input_np = np.random.randn(indices_input_np.shape[0]).astype(np.float32)
    shape_input = (245520.0,)
    net = op.ScatterNd()
    fact = AnyNetFactory(net, shape_input)
    with pytest.raises(TypeError):
        fact(Tensor(indices_input_np), Tensor(update_input_np))


'''
TEST_SUMMARY:scatternd算子测试，output check
'''


def test_scatternd_normal_output_check():
    fact = ScatterNdFactory((256, 1), (256,), (245520,))
    out = fact.forward_mindspore_impl()
    assert out.dtype == np.float16, out.shape == (245520,)


'''
TEST_SUMMARY:scatternd算子测试，input array
'''


def test_scatternd_abnormal_input_array():
    indices_input_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int32)
    update_input_np = np.random.randn(indices_input_np.shape[0]).astype(np.float32)
    shape_input = (245520,)
    net = op.ScatterNd()
    fact = AnyNetFactory(net, shape_input)
    with pytest.raises(TypeError):
        fact(np.array(indices_input_np), Tensor(update_input_np))


'''
TEST_SUMMARY:scatternd算子测试，input tuple
'''


def test_scatternd_abnormal_input_tuple():
    indices_input_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int32)
    update_input_np = np.random.randn(indices_input_np.shape[0]).astype(np.float32)
    shape_input = (245520,)
    net = op.ScatterNd()
    fact = AnyNetFactory(net, shape_input)
    with pytest.raises(TypeError):
        fact(tuple(indices_input_np), Tensor(update_input_np))


'''
TEST_SUMMARY:scatternd算子测试，input list
'''


def test_scatternd_abnormal_input_list():
    indices_input_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int32)
    update_input_np = np.random.randn(indices_input_np.shape[0]).astype(np.float32)
    shape_input = (245520,)
    net = op.ScatterNd()
    fact = AnyNetFactory(net, shape_input)
    with pytest.raises(TypeError):
        fact(list(indices_input_np), Tensor(update_input_np))


'''
TEST_SUMMARY:scatternd算子异常测试, update type :list.tuple,array
'''


def test_scatternd_exception_update_type():
    indices_input_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int32)
    update_input_np = np.random.randn(indices_input_np.shape[0]).astype(np.float32)
    shape_input = (245520,)
    net = op.ScatterNd()
    fact = AnyNetFactory(net, shape_input)
    with pytest.raises(TypeError):
        fact(Tensor(indices_input_np), list(update_input_np))

    indices_input_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int32)
    update_input_np = np.random.randn(indices_input_np.shape[0]).astype(np.float32)
    shape_input = (245520,)
    net = op.ScatterNd()
    fact = AnyNetFactory(net, shape_input)
    with pytest.raises(TypeError):
        fact(Tensor(indices_input_np), tuple(update_input_np))

    indices_input_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int32)
    update_input_np = np.random.randn(indices_input_np.shape[0]).astype(np.float32)
    shape_input = (245520,)
    net = op.ScatterNd()
    fact = AnyNetFactory(net, shape_input)
    with pytest.raises(TypeError):
        fact(Tensor(indices_input_np), np.array(update_input_np))


'''
TEST_SUMMARY:scatternd算子异常测试， update_shape=shape
'''


def test_scatternd_exception_update_value():
    with pytest.raises(ValueError):
        fact = ScatterNdFactory((256, 1), (245520,), (245520,))
        fact.forward_mindspore_impl()
