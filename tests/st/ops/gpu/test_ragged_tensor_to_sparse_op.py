import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops.operations.sparse_ops import RaggedTensorToSparse
import mindspore.common.dtype as mstype  
import mindspore as ms
import pytest
import tensorflow as tf
import time


class RaggedTensorToSparseNet(nn.Cell):
    def __init__(self):
        super(RaggedTensorToSparseNet,self).__init__()
        self.ragged_tensor_to_sparse = RaggedTensorToSparse()

    def construct(self, rt_nested_splits, rt_dense_values):
        return self.ragged_tensor_to_sparse(rt_nested_splits, rt_dense_values)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_cast_graph():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    context.set_context(device_id=2)
    # p1 = Tensor([0, 3, 3, 5, 6], ms.int64)
    # rt_nested_splits = [p1]
    # rt_dense_values = Tensor([[1,2], [2,2], [3,2], [4,2], [5,2], [6,2]], ms.int64)

    inputs = []
    p1 = Tensor(np.array([0, 3, 3, 5, 7]), dtype = mstype.int64)
    p2 = Tensor(np.array([0, 1, 3, 3, 8, 11, 11, 15]), dtype = mstype.int64)
    x0 = [p1, p2]
    inputs.append(x0)
    x1 = Tensor(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]), dtype = mstype.float16)
    inputs.append(x1)
    input0_np = []
    for i in range(0, len(inputs[0])):
        input0_np.append(inputs[0][i].asnumpy()) 
    input1_np = inputs[1].asnumpy()
    ragged_tensor_to_sparse = RaggedTensorToSparseNet()
    out1, out2, out3 = ragged_tensor_to_sparse(inputs[0], inputs[1])
    out1_expect= np.array([ [0, 0, 0],
                            [0, 1, 0],
                            [0, 1, 1],
                            [2, 0, 0],
                            [2, 0, 1],
                            [2, 0, 2],
                            [2, 0, 3],
                            [2, 0, 4],
                            [2, 1, 0],
                            [2, 1, 1],
                            [2, 1, 2],
                            [3, 1, 0],
                            [3, 1, 1],
                            [3, 1, 2],
                            [3, 1, 3]],dtype = np.int64)
    out2_expect = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype = np.float16)
    out3_expect = np.array([4, 3, 5], dtype = np.int64)
    assert np.allclose(out1.asnumpy(), out1_expect)
    assert np.allclose(out2.asnumpy(), out2_expect)
    assert np.allclose(out3.asnumpy(), out3_expect)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_cast_pynative():
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')

    inputs = []
    p1 = Tensor(np.array([0, 3, 3, 5, 7]), dtype = mstype.int64)
    p2 = Tensor(np.array([0, 1, 3, 3, 8, 11, 11, 15]), dtype = mstype.int64)
    x0 = [p1, p2]
    inputs.append(x0)
    x1 = Tensor(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]), dtype = mstype.float16)
    inputs.append(x1)
    input0_np = []
    for i in range(0, len(inputs[0])):
        input0_np.append(inputs[0][i].asnumpy()) 
    input1_np = inputs[1].asnumpy()
    ragged_tensor_to_sparse = RaggedTensorToSparseNet()
    out1, out2, out3 = ragged_tensor_to_sparse(inputs[0], inputs[1])
    out1_expect= np.array([ [0, 0, 0],
                            [0, 1, 0],
                            [0, 1, 1],
                            [2, 0, 0],
                            [2, 0, 1],
                            [2, 0, 2],
                            [2, 0, 3],
                            [2, 0, 4],
                            [2, 1, 0],
                            [2, 1, 1],
                            [2, 1, 2],
                            [3, 1, 0],
                            [3, 1, 1],
                            [3, 1, 2],
                            [3, 1, 3]],dtype = np.int64)
    out2_expect = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype = np.float16)
    out3_expect = np.array([4, 3, 5], dtype = np.int64)

    assert np.allclose(out1.asnumpy(), out1_expect)
    assert np.allclose(out2.asnumpy(), out2_expect)
    assert np.allclose(out3.asnumpy(), out3_expect)




def test2():
    context.set_context(device_id=2)
    inputs = []
    p0 = Tensor(np.array([0, 1, 2, 3, 4]), dtype = mstype.int64)
    p1 = Tensor(np.array([0, 3, 3, 5, 7]), dtype = mstype.int64)
    p2 = Tensor(np.array([0, 1, 3, 3, 8, 11, 11, 15]), dtype = mstype.int64)
    x0 = [p0, p1, p2]
    inputs.append(x0)
    x1 = Tensor(np.random.randn(15, 250, 32, 10, 8), dtype = mstype.float64)
    
    inputs.append(x1)

    rt_nested_splits_np = []
    for i in range(0, len(inputs[0])):
        rt_nested_splits_np.append(inputs[0][i].asnumpy()) 

    rt_dense_values_np = inputs[1].asnumpy()

    ragged_tensor_to_sparse = RaggedTensorToSparseNet() 
    out1 = ragged_tensor_to_sparse(inputs[0], inputs[1])
    print(out1[0])
    print(out1[1])
    print(out1[2])
    graph = tf.Graph()
    with graph.as_default():
        out = tf.raw_ops.RaggedTensorToSparse(
            rt_nested_splits = rt_nested_splits_np, rt_dense_values = rt_dense_values_np)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out)
    print(out_tf)
    assert np.allclose(out1[0].asnumpy(), out_tf[0])
    assert np.allclose(out1[1].asnumpy(), out_tf[1])
    assert np.allclose(out1[2].asnumpy(), out_tf[2])



def test3():
    # context.set_context(device_id=2)
    inputs = []
    p0 = np.sort(np.random.randint(15, size=(8,)))
    p0 = np.insert(p0, 0, 0)
    p0 = np.insert(p0, 9, 15)
    p0 = Tensor(p0, dtype = mstype.int64)
    p1 = np.sort(np.random.randint(len(p0)-1, size=(5,)))
    p1 = np.insert(p1, 0, 0)
    p1 = np.insert(p1, 6, len(p0)-1)
    p1 = Tensor(p1, dtype = mstype.int64)
    p2 = np.sort(np.random.randint(len(p1)-1, size=(3,)))
    p2 = np.insert(p2, 0, 0)
    p2 = np.insert(p2, 4, len(p1)-1)
    p2 = Tensor(p2, dtype = mstype.int64)
    x0 = [p2, p1, p0]
    print(x0)
    # p0 = Tensor(np.array([0, 1, 2, 3, 4]), dtype = mstype.int64)
    # p1 = Tensor(np.array([0, 3, 3, 5, 7]), dtype = mstype.int64)
    # p2 = Tensor(np.array([0, 1, 3, 3, 8, 11, 11, 15]), dtype = mstype.int64)
    # x0 = [p0, p1, p2]
    inputs.append(x0)
    x1 = Tensor(np.random.randn(15, 250, 32, 10, 8), dtype = mstype.float64)
    
    inputs.append(x1)

    rt_nested_splits_np = []
    for i in range(0, len(inputs[0])):
        rt_nested_splits_np.append(inputs[0][i].asnumpy()) 

    rt_dense_values_np = inputs[1].asnumpy()

    ragged_tensor_to_sparse = RaggedTensorToSparseNet() 
    out1 = ragged_tensor_to_sparse(inputs[0], inputs[1])
    print(out1[0])
    print(out1[1])
    print(out1[2])
    graph = tf.Graph()
    with graph.as_default():
        out = tf.raw_ops.RaggedTensorToSparse(
            rt_nested_splits = rt_nested_splits_np, rt_dense_values = rt_dense_values_np)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out)
    print(out_tf)
    assert np.allclose(out1[0].asnumpy(), out_tf[0])
    assert np.allclose(out1[1].asnumpy(), out_tf[1])
    assert np.allclose(out1[2].asnumpy(), out_tf[2])




