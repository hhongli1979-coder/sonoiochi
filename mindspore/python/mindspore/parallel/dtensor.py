# Copyright 2025 Huawei Technologies Co., Ltd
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
"""dtensor"""
import copy as cp
from mindspore.common.tensor import Tensor
from mindspore.common.parameter import Parameter
from mindspore.parallel import Layout
from mindspore.parallel.spmd._op_dispatch import OpDispatcher
from mindspore._c_expression import NoFallbackGuard
from mindspore.parallel.tensor_redistribution import _tensor_redistribution

global _OP_DISPATCHER
_OP_DISPATCHER = OpDispatcher()


class DTensor(Tensor):
    """
    DTensor
    """
    _local_tensor: Tensor
    _layout: Layout
    #
    # _op_dispatcher:

    def __new__(cls, local_tensor: Tensor, layout: Layout) -> "DTensor":
        t = Tensor._make_subclass(cls, local_tensor)
        t._local_tensor = local_tensor
        t._layout = layout
        return t

    def __init__(self, local_tensor, layout):
        pass

    def asnumpy(self):
        return self._local_tensor.asnumpy()

    def __str__(self):
        return str(self._local_tensor)

    def __fallback__(cls, func, args={}, kwargs=None):
        if kwargs is None:
            kwargs = {}

        out = _OP_DISPATCHER.dispatch(func, args, kwargs)
        return out

    def _need_contiguous(self):
        """_need_contiguous"""
        return self._local_tensor._need_contiguous()

    @property
    def layout(self):
        if not hasattr(self, '_layout'):
            return None
        return self._layout

    @staticmethod
    def from_local(local_tensor: Tensor, layout: Layout):
        d_tensor =  DTensor(local_tensor, layout)
        return d_tensor

    def to_local(self):
        """covert global_tensor to local_tensor"""
        return self._local_tensor

    @property
    def shape(self):
        """
        For details, please refer to :func:`mindspore.ops.shape`.

        Examples:
            >>> from mindspore import Tensor
            >>> from mindspore.parallel import DTensor, Layout
            >>> import numpy as np
            >>> x = Tensor(np.array([[1, 2], [3, 4]]))
            >>> layout = Layout((2, 2), ("dp", "tp"))
            >>> d_x = DTensor.from_local(x, layout("dp", "tp"))
            >>> print(d_x.shape)
            (4, 4)
        """
        return self._layout.get_global_shape(self._local_tensor.shape)

    @property
    def local_shape(self):
        """
        For details, please refer to :func:`mindspore.ops.shape`.

        Examples:
            >>> from mindspore import Tensor
            >>> from mindspore.parallel import DTensor, Layout
            >>> import numpy as np
            >>> x = Tensor(np.array([[1, 2], [3, 4]]))
            >>> layout = Layout((2, 2), ("dp", "tp"))
            >>> d_x = DTensor.from_local(x, layout("dp", "tp"))
            >>> print(d_x.shape)
            (4, 4)
        """
        return self._local_tensor.shape

    def redistribute(self, dst_layout):
        out = _tensor_redistribution.redistribution(self, dst_layout)
        return out

    def reduce_partial(self):
        if not self.layout:
            return self
        to_layout = cp.deepcopy(self.layout)
        to_layout.reset_partial()
        out = _tensor_redistribution.reduce_partial(self, to_layout)
        return out


class DParameter(Parameter):
    """Dparameter"""
    def __new__(cls, local_param: Parameter, layout: Layout) -> "DParameter":
        t = Parameter.__new__(cls, Parameter)
        t._local_parameter = local_param
        t._layout = layout
        return t

    def __fallback__(cls, func, args={}, kwargs=None):
        if kwargs is None:
            kwargs = {}

        with NoFallbackGuard():
            out = _OP_DISPATCHER.dispatch(func, args, kwargs)
            return DTensor(out)
    @property
    def layout(self):
        if not hasattr(self, '_layout'):
            return None
        return self._layout

    @staticmethod
    def from_local(local_param: Parameter, layout: Layout):
        d_param =  DParameter(local_param, layout)
        return d_param

    def to_local(self):
        """covert global_tensor to local_tensor"""
        return self._local_parameter

    @property
    def shape(self):
        """
        For details, please refer to :func:`mindspore.ops.shape`.

        Examples:
            >>> from mindspore import Tensor
            >>> from mindspore.parallel import DTensor, Layout
            >>> import numpy as np
            >>> x = Tensor(np.array([[1, 2], [3, 4]]))
            >>> layout = Layout((2, 2), ("dp", "tp"))
            >>> d_x = DTensor.from_local(x, layout("dp", "tp"))
            >>> print(d_x.shape)
            (4, 4)
        """
        return self._layout.get_global_shape(self._local_parameter.shape)

    @property
    def local_shape(self):
        """
        For details, please refer to :func:`mindspore.ops.shape`.

        Examples:
            >>> from mindspore import Tensor
            >>> from mindspore.parallel import DTensor, Layout
            >>> import numpy as np
            >>> x = Tensor(np.array([[1, 2], [3, 4]]))
            >>> layout = Layout((2, 2), ("dp", "tp"))
            >>> d_x = DTensor.from_local(x, layout("dp", "tp"))
            >>> print(d_x.shape)
            (4, 4)
        """
        return self._local_parameter.shape
