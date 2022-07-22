from ..share import AnyNetFactory
import numpy as np
from ..share.ops.nn.matrixsetdiag_ops import MatrixSetDiag, MatrixSetDiagFactory
from mindspore import Tensor
import pytest

'''
TEST_SUMMARY:matrixsetdiag算子正向测试, x_shape=(128,1024), dtype=fp32
'''


def test_matrixsetdiag_input_2d():
    fact = MatrixSetDiagFactory(x_shape=(128, 1024), diagonal_shape=(128,), dtype1=np.float32,
                                dtype2=np.float32)
    fact.forward_cmp()


