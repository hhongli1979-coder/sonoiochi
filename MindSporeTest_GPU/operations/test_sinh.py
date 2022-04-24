from ..share.ops.primitive.sinh_ops import SinhFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.sinh_ops import Sinh
import numpy as np
import pytest

'''
TEST_SUMMARY:sinh 增加5-7d穿插dtype验证
'''


def test_sinh_input_and_dtype():
    fact = SinhFactory(intput_x_shape=(128, 56, 128), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SinhFactory(intput_x_shape=(2,), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SinhFactory(intput_x_shape=(2, 16), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SinhFactory(intput_x_shape=(2, 16, 5), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SinhFactory(intput_x_shape=(2, 16, 8, 9), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SinhFactory(intput_x_shape=(2, 16, 5, 8, 10), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


