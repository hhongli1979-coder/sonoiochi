# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Generator"""
import os

import numpy as np

from mindspore import context
from mindspore.common.parameter import Parameter
from mindspore.common import Tensor
from mindspore.common import dtype as mstype
from mindspore.ops.operations._inner_ops import Generator as GeneratorOp
from mindspore.ops.operations._sequence_ops import TensorToScalar
from mindspore.ops.primitive import _primexpr
from enum import IntEnum


class GeneratorCmd(IntEnum):
    STEP = 0,
    SEED = 1,
    GET_STATE = 2,
    SET_STATE = 3,
    UNPACK_STATE = 4


@_primexpr
def graph_mode_condition():
    """Check if in graph mode"""
    return context.get_context("mode") == context.GRAPH_MODE


def jit_class(cls):
    """Make class recognizable in graph mode"""
    setattr(cls, '__ms_class__', True)
    return cls


@jit_class
class Generator:
    """
    A generator that manages the state of random numbers and provides seed and offset for random functions.
    When the seed and offset are fixed, the random function generates the same random sequence.

    Inputs:
        - **step** (int) - Set the step size for offset update.

    Outputs:
        Tuple consisting of the seed and offset of generator.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore.nn import Generator
        >>> import numpy as np
        >>> np.random.seed(10)
        >>> ms.set_context(mode=1)
        >>> generator = Generator()
        >>> print(generator.get_state())
        (Tensor(shape=[], dtype=Int32, value= 0), Tensor(shape=[], dtype=Int32, value= 0))
        >>> print(generator(12))
        (0, 0)
        >>> print(generator.get_state())
        (Tensor(shape=[], dtype=Int32, value= 0), Tensor(shape=[], dtype=Int32, value= 12))
        >>> generator.manual_seed(20)
        >>> print(generator.get_state())
        (Tensor(shape=[], dtype=Int32, value= 20), Tensor(shape=[], dtype=Int32, value= 0))
        >>> print(generator.seed())
        1165313289
        >>> print(generator.initial_seed())
        1165313289
    """

    def __init__(self):
        # used in graph mode
        self._seed = Parameter(Tensor(0, mstype.int64),
                               name="seed", requires_grad=False)
        self._offset = Parameter(
            Tensor(0, mstype.int64), name="offset", requires_grad=False)

        # used in pynative mode
        self._seed_val = 0
        self._offset_val = 0

        self._generator = GeneratorOp().set_device("CPU")
        self._to_scalar = TensorToScalar()

    def set_state(self, state):  # pylint: disable=redefined-outer-name
        """
        Sets the generator state.

        Args:
            state (tensor): target state of the generator.
        """
        seed, offset = self._generator(GeneratorCmd.UNPACK_STATE, (state,))
        if graph_mode_condition():
            self._generator(GeneratorCmd.SET_STATE,
                            (self._seed, self._offset, seed, offset))
        else:
            self._seed_val = self._to_scalar(seed)
            self._offset_val = self._to_scalar(offset)

    def get_state(self):
        """
        Get the generator state.

        Returns:
            Tensor, generator state.
        """
        if graph_mode_condition():
            return self._generator(GeneratorCmd.GET_STATE, (self._seed, self._offset))[0]
        return self._generator(GeneratorCmd.GET_STATE, (self._seed_val, self._offset_val))[0]

    def seed(self):  # pylint: disable=redefined-outer-name
        """
        Generate random seeds that can be used as seeds for generator.

        Returns:
            Tensor, randomly generated seeds.
        """
        seed = self._to_scalar(self._generator(
            GeneratorCmd.SEED, (self._seed, self._offset))[0])
        if not graph_mode_condition():
            self._seed_val = seed
            self._offset_val = 0
        return seed

    def manual_seed(self, seed):  # pylint: disable=redefined-outer-name
        """
        Sets the generator seed.

        Args:
            seed (int): Sets the generator seed.

        Returns:
            The generator self.
        """
        if graph_mode_condition():
            self._seed.set_data(seed)
            self._offset.set_data(0)
        else:
            self._seed_val = seed if isinstance(
                seed, int) else self._to_scalar(seed)
            self._offset_val = 0
        return self

    def initial_seed(self):
        """
        Return the initial seed of generator.

        Returns:
            The initial seed of generator.
        """
        if graph_mode_condition():
            return self._to_scalar(self._seed)
        return self._seed_val

    def _step(self, step):
        """
        Return current seed and offset, and update offset for the next call.

        Args:
            step (int, Tensor): Update offset by step.

        Returns:
            Current seed and offset.
        """
        if graph_mode_condition():
            return self._seed.value(), self._generator(GeneratorCmd.STEP, (self._offset, step,))[0]

        step = step if isinstance(step, int) else self._to_scalar(step)
        offset_val = self._offset_val
        self._offset_val += step
        return self._seed_val, offset_val


default_generator = Generator()
default_generator.seed()


def seed():  # pylint: disable=redefined-outer-name
    """
    Generate random seeds that can be used as seeds for default generator.

    Returns:
        Randomly generated seeds.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore.nn import seed
        >>> np.random.seed(20)
        >>> print(seed())
        1663920602
    """
    return default_generator.seed()


def manual_seed(seed):  # pylint: disable=redefined-outer-name
    """
    Sets the default generator seed.

    Args:
        seed (int): Sets the default generator seed.

    Returns:
        The default generator self.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore.nn import manual_seed, initial_seed
        >>> manual_seed(13)
        >>> print(initial_seed())
        13
    """
    default_generator.manual_seed(seed)


def initial_seed():
    """
    Return the initial seed of default generator.

    Returns:
        The initial seed of default generator.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore.nn import manual_seed, initial_seed
        >>> manual_seed(14)
        >>> print(initial_seed())
        14
    """
    return default_generator.initial_seed()


def get_rng_state():
    """
    Get the default generator state.

    Returns:
        Tuple consisting of the seed and offset of default generator.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore.nn import get_rng_state
        >>> np.random.seed(20)
        >>> print(get_rng_state())
        (Tensor(shape=[], dtype=Int32, value= 378518883), Tensor(shape=[], dtype=Int32, value= 0))
    """
    return default_generator.get_state()


def set_rng_state(state):  # pylint: disable=redefined-outer-name
    """
    Sets the default generator state.

    Args:
        state (Tensor): the target state

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore.nn import set_rng_state, get_rng_state
        >>> set_rng_state(10)
        >>> print(get_rng_state())
        (Tensor(shape=[], dtype=Int32, value= 10), Tensor(shape=[], dtype=Int32, value= 0))
    """
    default_generator.set_state(state)


__all__ = ["Generator", "default_generator", "seed", "manual_seed", "initial_seed", "set_rng_state", "get_rng_state"]
