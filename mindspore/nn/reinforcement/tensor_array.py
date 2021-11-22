# Copyright 2021 Huawei Technologies Co., Ltd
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
"""
TensorArray
"""
from mindspore.nn.cell import Cell
from mindspore.ops import operations as ops

class TensorArray(Cell):
    r"""TensorArray: a dynamic array.

    Args:
        dtype (mindspore.dtype): the data type in the TensorArray.
        element_shape (List[int]): the shape of each tensor in a TensorArray.

    Supported Platforms:
        ``GPU``

    Examples:
        >>> import mindspore
        >>> import mindspore.nn as nn
        >>> ta = nn.TensorArray(mindspore.int64, ())
        >>> ta.write(0, 1)
        >>> ta.write(1, 2)
        >>> ans = ta.read(1)
        >>> print(ans)
        2
        >>> s = ta.stack()
        >>> print(s)
        [1 2]
        >>> ta.clear()
        >>> ta.write(0, 3)
        >>> ans = ta.read(0)
        >>> print(ans)
        3
        >>> ta.close()
    """
    def __init__(self, dtype, element_shape):
        """Initialize TensorArray"""
        super(TensorArray, self).__init__()
        self.create_tensor_array = ops.TensorArrayCreate(dtype, element_shape)
        self.handle_ = self.create_tensor_array().asnumpy().item()
        self.tensor_array_write = ops.TensorArrayWrite(self.handle_)
        self.tensor_array_read = ops.TensorArrayRead(dtype, element_shape, self.handle_)
        self.tensor_array_close = ops.TensorArrayClose(self.handle_)
        self.tensor_array_clear = ops.TensorArrayClear(self.handle_)
        self.tensor_array_stack = ops.TensorArrayStack(dtype, element_shape, self.handle_)

    def write(self, index, value):
        """
        Write tensor to TensorArray in position index.

        Args:
            index (mindspore.int64): The position to write.
            value (Tensor): The value to add into the TensorArray.
        
        Returns:
            Bool, true.
        """
        self.tensor_array_write(index, value)
        return True

    def read(self, index):
        """
        Read tensor form the TensorArray by the given position index.

        Args:
            index (mindspore.int64): The given index to get the tensor.
        
        Returns:
            Tensor, the value in position index.

        """
        value = self.tensor_array_read(index)
        return value

    def close(self):
        """
        Close the created TensorArray.

        .. warning::
            Once close the TensorArray, every functions belong to this TensorArray will be disaviliable.
            Every resources created in TensorArray will be removed. If this TensorArray will be used in next step
            or somewhere, eg: next loop, please use `clear` instead.
        """
        self.tensor_array_close()
        return True

    def clear(self):
        """
        Clear the created TensorArray. Only reset the TensorArray, clear the data and reset the size
        in TensorArray and keep the instance of this TensorArray.
        """
        self.tensor_array_clear()
        return True

    def stack(self):
        """
        Stack the values in TensorArray into a stacked Tensor.

        Returns:
            Tensor, all the values will be stacked into one tensor.
        """
        ans = self.tensor_array_stack()
        return ans
