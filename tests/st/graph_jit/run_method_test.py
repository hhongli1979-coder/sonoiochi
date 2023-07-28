import pytest
import numpy as onp
from mindspore import Tensor, context, Parameter
from mindspore import GraphJit, jit
#from mindspore import numpy as np
import numpy as np
import mindspore.ops as ops
def match_array(actual, expected, error=0, err_msg=''):

    if isinstance(actual, Tensor):
        actual = actual.asnumpy()

    if isinstance(expected, Tensor):
        expected = expected.asnumpy()
    if error > 0:
        onp.testing.assert_almost_equal(actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)

class ExpandDimsTest():
    def __init__(self, axis):
        self.expandDims = ops.ExpandDims()
        self.axis = axis

    @GraphJit
    def test1(self, input_x):
        return self.expandDims(input_x, self.axis)

    @jit
    def test2(self, input_x):
        return self.expandDims(input_x, self.axis)

@pytest.mark.parametrize('input_x', [Tensor(np.ones((2,2,2,2)).astype(np.float32))])
def test_method_annotation(input_x):
    axis = 0
    expand_dim = ExpandDimsTest(axis)
    res = expand_dim.test1(input_x)
    ms_res = expand_dim.test2(input_x)
    match_array(res, ms_res, error=0, err_msg=str(ms_res))
