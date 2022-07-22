from ..share import AnyNetFactory
import numpy as np
from ..share.ops.nn.matrixdiag_ops import MatrixDiag, MatrixDiagFactory
import pytest

'''
TEST_SUMMARY:matrixdiag算子正向测试, x_shape=(1024,), dtype=uint8
问题单
'''


def test_matrixdiag_input_1d():
    fact = MatrixDiagFactory(x_shape=(1024,), dtype=np.uint8)
    fact.forward_cmp()


