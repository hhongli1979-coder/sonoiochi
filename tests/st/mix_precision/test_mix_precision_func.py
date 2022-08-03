import numpy as np
import mindspore
from mindspore import Tensor, Parameter, amp
from mindspore.common import dtype as mstype


def test_all_finite():
    """
    Feature: test all_finite function.
    Description: the function can returns a scalar Tensor indicating whether the inputs are finite.
    Expectation: given a non finite iterable Tensor, it returns `Tensor(False)`.
    """
    x = (Tensor(np.array([np.log(-1), 1.0]), mindspore.float16),
         Tensor(np.array([0.0]), mindspore.float16))
    res = amp.all_finite(x)
    assert not res


def test_static_loss_scaler():
    """
    Feature: test StaticLossScaler.
    Description: `scale` and `unscale` are used to scale up loss value and scale down the grads.
    Expectation: the scaled and unscaled value are correct.
    """
    loss_scaler = amp.StaticLossScaler(scale_value=2**10)

    loss_value = Tensor([1.], mindspore.float32)
    scaled_loss_value = loss_scaler.scale(loss_value)
    grads = (Tensor(np.array([1.5, 1.0]), mindspore.float16),
             Tensor(np.array([1.2]), mindspore.float16))
    unscaled_grads = loss_scaler.unscale(grads)
    assert scaled_loss_value == loss_value * 1024
    assert (unscaled_grads[0] == grads[0] / 1024.).all()
    assert (unscaled_grads[1] == grads[1] / 1024.).all()


def test_dynamic_loss_scaler():
    """
    Feature: test DynamicLossScaler.
    Description: the `scale_value` can be adjusted dependent on whether grads are finite.
    Expectation: the `scale_value` can be adjusted correctly.
    """
    loss_scaler = amp.DynamicLossScaler(scale_value=2**10, scale_factor=2, scale_window=50)

    grads = (Tensor(np.array([0.5, 1.0]), mindspore.float16),
             Tensor(np.array([0.2]), mindspore.float16))
    unscaled_grads = loss_scaler.unscale(grads)
    grads_finite = amp.all_finite(unscaled_grads)
    loss_scaler.counter = Parameter(Tensor(49, dtype=mstype.int32))
    loss_scaler.adjust(grads_finite)
    assert loss_scaler.scale_value.asnumpy() == np.array(2048.)

    grads = (Tensor(np.array([np.log(-1), 1.0]), mindspore.float16),
             Tensor(np.array([0.2]), mindspore.float16))
    unscaled_grads = loss_scaler.unscale(grads)
    grads_finite = amp.all_finite(unscaled_grads)
    loss_scaler.scale_value = Parameter(Tensor(2**10, dtype=mstype.float32))
    loss_scaler.adjust(grads_finite)
    assert loss_scaler.scale_value.asnumpy() == np.array(512.)
