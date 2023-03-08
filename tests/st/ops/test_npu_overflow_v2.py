import pytest

from mindspore.ops.operations.math_ops import NPUGetFloatStatusV2, NPUClearFloatStatusV2
from mindspore import Tensor, nn, ops
from mindspore import dtype as mstype
import mindspore as ms

ms.set_context(device_target="Ascend")


class OverFlowNetV2GetStatusAfterClear(nn.Cell):
    def __init__(self):
        super(OverFlowNetV2GetStatusAfterClear, self).__init__()
        self.mul = ops.Mul()
        self.sub = ops.Sub()
        self.base = Tensor(0, mstype.int32)
        self.reduce_all = ops.ReduceAll(keep_dims=False)
        self.equal = ops.Equal()

    def start_overflow_check(self, pre_cond, compute_input):
        status = Tensor([0] * 8, mstype.int32)
        status = ops.depend(status, pre_cond)
        # clear overflow buffer
        clear_status = NPUClearFloatStatusV2()(status)
        compute_input = ops.depend(compute_input, clear_status)
        return status, compute_input

    def get_overflow_status(self, status, compute_output):
        status = ops.depend(status, compute_output)
        get_status = NPUGetFloatStatusV2()(status)
        status = ops.depend(status, get_status)
        clear_status = NPUClearFloatStatusV2()(status)
        get_status = ops.depend(get_status, clear_status)
        flag = self.equal(self.base, get_status)
        overall_finite = self.reduce_all(flag)
        return not overall_finite

    def construct(self, x1, x2):
        y1 = self.mul(x1, x1)
        status, comput_input = self.start_overflow_check(y1, x2)
        y2 = self.sub(y1, comput_input)
        cond = self.get_overflow_status(status, y2)
        return cond


class OverFlowNetV2GetStatus(nn.Cell):
    def __init__(self):
        super(OverFlowNetV2GetStatus, self).__init__()
        self.add = ops.Add()
        self.mul = ops.Mul()
        self.base = Tensor(0, mstype.int32)
        self.reduce_all = ops.ReduceAll(keep_dims=False)
        self.equal = ops.Equal()

    def start_overflow_check(self, pre_cond, compute_input):
        status = Tensor([0] * 8, mstype.int32)
        status = ops.depend(status, pre_cond)
        # clear overflow buffer
        clear_status = NPUClearFloatStatusV2()(status)
        compute_input = ops.depend(compute_input, clear_status)
        return status, compute_input

    def get_overflow_status(self, status, compute_output):
        status = ops.depend(status, compute_output)
        get_status = NPUGetFloatStatusV2()(status)
        status = ops.depend(status, get_status)
        clear_status = NPUClearFloatStatusV2()(status)
        get_status = ops.depend(get_status, clear_status)
        flag = self.equal(self.base, get_status)
        overall_finite = self.reduce_all(flag)
        return not overall_finite

    def construct(self, x1, x2):
        y1 = self.add(x1, x1)
        status, comput_input = self.start_overflow_check(y1, x2)
        y2 = self.mul(y1, comput_input)
        cond = self.get_overflow_status(status, y2)
        return cond


@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_v2_overflow_get_after_clear(mode):
    """
    Feature: overflow check v2
    Description: Verify the result of get_status after clear
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = OverFlowNetV2GetStatusAfterClear()
    output = net(Tensor(65504, mstype.float16), Tensor(1, mstype.float16))
    assert not output


@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_v2_clear_overflow_get(mode):
    """
    Feature: overflow check v2
    Description: Verify the result of get_status when overflow
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = OverFlowNetV2GetStatus()
    output = net(Tensor(1, mstype.float16), Tensor(65504, mstype.float16))
    assert output
