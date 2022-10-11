import numpy as np
import tensorflow as tf
from mindspore.ops import operations as op
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from mindspore.common import dtype_to_nptype
from mindspore import log as logger
from ...meta import OpsFactory
from ...utils import allclose_nparray
from ...grad import GradOfFirstInput
tf.compat.v1.disable_eager_execution()

class Cast(Cell):
    def __init__(self):
        super().__init__()
        self.cast = op.Cast()

    def construct(self, x, dtype):
        return self.cast(x, dtype)

class CastMock(OpsFactory):
    def __init__(self, inputs=None, grads=None):
        super(CastMock, self).__init__() 
        self.x = inputs[0] #输入值
        self.dtype = inputs[1] #输入需转换的数据类型，默认为mindspor类型
        self.indices_ms_type = inputs[0].dtype #获取输入值的数据类型
        self.indices_dtype = dtype_to_nptype(self.indices_ms_type) #获取输入值的np数据类型
        self.x_np = self.x.asnumpy().astype(self.indices_dtype) #将输入值转换为np值
        self.dtype_np = dtype_to_nptype(self.dtype) #将待转换的数据类型从mindspore转换为np类型
        self.test_tf = np.array([1], dtype=self.dtype_np) 
        self.dtype_tf = tf.convert_to_tensor(self.test_tf, self.dtype_np).dtype #将待转换的数据类型从np类型转换为tf类型


    def forward_mindspore_impl(self):
        net = Cast()
        out = net(self.x, self.dtype)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        if self.dtype_np == np.uint32 or np.uint64:
            x = tf.Variable(self.x.asnumpy().astype(np.int64))
        elif self.dtype_np == np.float16: 
            x = tf.Variable(self.x.asnumpy().astype(np.float32))
        else:      
            x = tf.Variable(self.x.asnumpy().astype(self.indices_dtype))
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.cast(x, self.dtype_tf))
        return out.astype(self.dtype_np)
        
    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        print('--------------输入值----------------')
        print(self.x)
        print('--------------输入需转换的数据类型，默认为mindspor类型----------------')
        print(self.dtype)
        print('--------------获取输入值的数据类型----------------')
        print(self.indices_ms_type)
        print('--------------获取输入值的np数据类型---------------')
        print(self.indices_dtype)
        print('--------------将输入值转换为np值----------------')
        print(self.x_np)
        print('--------------将待转换的数据类型从mindspore转换为np类型----------------')
        print(self.dtype_np)
        print('--------------将待转换的数据类型从np类型转换为tf类型---------------')
        print(self.dtype_tf)
        print('--------------mindspore的输出-------------------------')   
        print(out_mindspore)
        print('--------------tensorflow的输出------------------------')
        print(out_tf)
        if self.dtype_np == np.complex64 or np.complex128:
            ms_real = np.real(out_mindspore)
            py_real = np.real(out_tf)
            ms_imag = np.imag(out_mindspore)
            py_imag = np.imag(out_tf)
            allclose_nparray(py_real, ms_real, self.loss, self.loss)
            allclose_nparray(py_imag, ms_imag, self.loss, self.loss)     
        else:   
            allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)
