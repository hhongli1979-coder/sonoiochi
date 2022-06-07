import numpy as np
import pytest

import mindspore.context as context
from mindspore import Tensor
import mindspore.nn as nn
import mindspore.ops.operations.nn_ops as nn_ops
from mindspore.common import dtype as mstype

context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')

class NetNthElement(nn.Cell):
    def __init__(self, reverse):
        super().__init__()
        self.nth_element = nn_ops.NthElement(reverse=reverse)

    def construct(self, x, k):
        return self.nth_element(x, k)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nth_element_1d():
    for mode in [context.PYNATIVE_MODE, context.GRAPH_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        input = Tensor(np.random.random((15,)).astype(np.float32), dtype=mstype.float32)
        input_np = input.asnumpy()
        n = Tensor(2).astype("int32")
        input_n = n.asnumpy()
        NthElement = NetNthElement(reverse=True)
        output = NthElement(input,n)
        expect = np.sort(input_np, axis=-1)[..., ::-1][..., input_n].astype(np.float32)
        assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nth_element_7d():
    for mode in [context.PYNATIVE_MODE, context.GRAPH_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        input = Tensor(np.random.randint(127, size=(2, 2, 3, 10, 3, 2, 8)).astype(np.int64), dtype=mstype.int64)
        input_np = input.asnumpy()
        n = Tensor(7).astype("int32")
        input_n = n.asnumpy()
        NthElement = NetNthElement(reverse=True)
        output = NthElement(input,n)
        expect = np.sort(input_np, axis=-1)[..., ::-1][..., input_n].astype(np.float32)
        assert (output.asnumpy() == expect).all()