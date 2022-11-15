import numpy as np
import pytest
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
#from mindspore.ops import operations as P
import mindspore.common.dtype as mstype  
from mindspore.ops.operations.math_ops import Eig

import tensorflow as tf
class Net(nn.Cell):
    def __init__(self,compute_v):
        super(Net, self).__init__()
        self.eig = Eig(compute_v)
        # self.compute_v=compute_v
    def construct(self, x):
        return self.eig(x)
    
@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_tf_fp32():
    print(tf.__version__) 
    x=tf.convert_to_tensor(np.array([[1.+1.j,1.+1.j], [2.+4.j,1.+1.j]]).astype(np.complex64))
    u, v  = tf.raw_ops.Eig(input=x,Tout=tf.complex64,compute_v=True)
    #u, v = eig(x)
    print("test_tf_fp32")
    type =u.dtype
    print(f"type:{type}")
    print(f"u\n{u}")
    print(f"v\n{v}") 
    
""" ----------------------------实数测试------------------------------------ """
""" @pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_eig_fp32():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    #x = Tensor(np.arange(9).reshape((3,3)).astype(np.float32))
    x=Tensor(np.array([[1.0, 0.0], [0.0, 2.0]]).astype(np.float32))
    net = Net(True)
    u,v=net(x)
    print("test_eig_fp32")
    type = u.asnumpy().dtype
    print(f"type:{type}")
    print(f"u\n{u}")
    print(f"v\n{v}")
    #assert type == 'float32' 
    
@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_eig_pynative_fp32():
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    x=Tensor(np.array([[1.0, 0.0], [0.0, 2.0]]).astype(np.float32))
    eig = Eig(compute_v=True)
    u,v = eig(x)
    print("test_eig_pynative_fp32")
    type = u.asnumpy().dtype
    print(f"type:{type}")
    print(f"u\n{u}")
    print(f"v\n{v}")

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_eig_fp64():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    #x = Tensor(np.arange(9).reshape((3,3)).astype(np.float32))
    x=Tensor(np.array([[1.0, 0.0], [0.0, 2.0]]).astype(np.float64))
    net = Net(True)
    u,v=net(x)
    print("test_eig_fp64")
    type = u.asnumpy().dtype
    print(f"type:{type}")
    print(f"u\n{u}")
    print(f"v\n{v}")
    #assert type == 'float32' 
    
@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_eig_pynative_fp64():
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    x=Tensor(np.array([[1.0, 0.0], [0.0, 2.0]]).astype(np.float64))
    eig = Eig(compute_v=True)
    u = eig(x)
    print("test_eig_pynative_fp64")
    #type = u.asnumpy().dtype
    #print(f"type:{type}")
    print(f"u\n{u}")
    #print(f"v\n{v}") """
    
""" ----------------------------复数测试------------------------------------ """

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_eig_cmplex64():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    #x = Tensor(np.arange(9).reshape((3,3)).astype(np.float32))
    x=Tensor(np.array([[1.+1.j,1.+1.j], [2.+4.j,1.+1.j]]).astype(np.complex64))
    net = Net(True)
    u,v=net(x)
    print("test_eig_cmplex64")
    type = u.asnumpy().dtype
    print(f"type:{type}")
    print(f"u\n{u}")
    print(f"v\n{v}")
    #assert type == 'float32' 
    
@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_eig_pynative_cmplex64():
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    x=Tensor(np.array([[1.+1.j,1.+1.j], [2.+4.j,1.+1.j]]).astype(np.complex64))
    eig = Eig(compute_v=True)
    u,v = eig(x)
    print("test_eig_pynative_cmplex64")
    type = u.asnumpy().dtype
    print(f"type:{type}")
    print(f"u\n{u}")
    print(f"v\n{v}")

