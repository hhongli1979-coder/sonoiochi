import numpy as np
import pytest

import mindspore as ms
from mindspore.ops.function.math_func import bernoulli_ext

from tests.mark_utils import arg_mark
from tests.st.utils import test_utils


@test_utils.run_with_mode
@test_utils.run_with_cell
def run_bernoulli(input, generator=None):
    return bernoulli_ext(input, generator=generator)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative', 'kbk'])
def test_bernoulli_normal(mode):
    """
    Feature: bernoulli function.
    Description: test function bernoulli
    Expectation: expect correct result.
    """
    shape = (5, 5)
    input_x = ms.Tensor(np.random.rand(*shape), dtype=ms.float64)
    output = run_bernoulli(input_x, mode=mode).asnumpy()
    assert np.isin(output, [0, 1]).all()
    assert output.dtype == np.float64


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative', 'kbk'])
def test_bernoulli_randomness(mode):
    """
    Feature: rand function.
    Description: test randomness of rand
    Expectation: expect correct result.
    """
    generator = ms.Generator()
    generator.seed()

    shape = (5, 5)
    input_x = ms.Tensor(np.random.rand(*shape), dtype=ms.float64)

    output1 = run_bernoulli(input_x, generator=generator, mode=mode).asnumpy()
    output2 = run_bernoulli(input_x, generator=generator, mode=mode).asnumpy()

    assert np.any(output1 != output2)

    state = generator.get_state()
    output1 = run_bernoulli(input_x, generator=generator, mode=mode).asnumpy()
    generator.set_state(state)
    output2 = run_bernoulli(input_x, generator=generator, mode=mode).asnumpy()

    assert np.all(output1 == output2)
