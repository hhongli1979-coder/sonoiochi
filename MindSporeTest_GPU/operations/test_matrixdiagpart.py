from ..share import AnyNetFactory
import numpy as np
from ..share.ops.nn.matrixdiagpart_ops import MatrixDiagPart, MatrixDiagPartFactory
import pytest

'''
TEST_SUMMARY:MatrixDiagPartFactory算子正向测试, x_shape=(128, 3), dtype=fp32
'''


def test_matrixdiagpart_input_2d():
    fact = MatrixDiagPartFactory(x_shape=(128, 3), dtype=np.float32)
    fact.forward_cmp()


