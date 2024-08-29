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
from mindspore.common.tensor import Tensor
from mindspore._c_expression import Tensor as Tensor_
from mindspore._c_expression import combine_tensor_list_contiguous as combine_tensor_list
from mindspore._c_expression import slice_by_tensor_index, slice_by_padding_shape
from mindspore.common.api import _convert_python_data


def combine_tensor_list_contiguous(tensor_list, enable_mem_align=True):
    return ContiguousTensorsHandle(tensor_list, enable_mem_align)


class ContiguousTensorsHandle:
    """
ContiguousTensorsHandle is a handle manage continuous memory.

Note:
    Used for a contiguous memory create. The handle can slice the memory with tensor_list's index.

Args:
    tensor_list ([Tensor, ...]): The tensor list to be stored. The handle will create device_address and malloc memory.
    enable_mem_align (bool): Whether the Contiguous Tensors enable memory align.
        Default: ``True`` .

Outputs:
    ContiguousTensorsHandle. 1 dims tensor with contiguous memory.

Examples:
    >>> import numpy as np
    >>> import mindspore as ms
    >>> from mindspore import Tensor
    >>> from mindspore.common.contiguous_tensors_handle import combine_tensor_list_contiguous
    >>> x = Tensor(np.array([1, 2, 3]).astype(np.float32))
    >>> y = Tensor(np.array([4, 5, 6]).astype(np.float32))
    >>> handle = combine_tensor_list_contiguous([x, y], True)
    >>> print(handle[0].shape)
    [1]
    >>> print(handle[3: 6].asnumpy())
    [4, 5, 6]
    >>> print(output.slice_by_tensor_index(0, 2).shape)
    [131]
    >>> print(output.slice_by_tensor_index(0, 1).asnumpy())
    [1, 2, 3]
"""

    def __init__(self, tensor_list, enable_mem_align):
        if isinstance(tensor_list, (list, tuple)):
            for tensor in tensor_list:
                if not isinstance(tensor, (Tensor, Tensor_)):
                    raise TypeError(f"input list must be [Tensor, ...].")
            if isinstance(tensor_list, list):
                self.tensor_list = tuple(tensor_list)
        else:
            raise TypeError(f"input list must be [Tensor, ...].")
        if not isinstance(enable_mem_align, bool):
            raise TypeError(f"enable_mem_align must be bool.")
        if not enable_mem_align:
            raise ValueError(f"disable_mem_align is not supported.")
        padding_sizes_pair = combine_tensor_list(self.tensor_list, enable_mem_align)
        self.before_padding_sizes = padding_sizes_pair[0]
        self.after_padding_sizes = padding_sizes_pair[1]
        self.total_padding_size = sum(self.after_padding_sizes)
        self.handle_shape = self.total_padding_size / (self.before_padding_sizes[0] / sum(self.tensor_list[0].shape))
        self.enable_mem_align = enable_mem_align

    def __getitem__(self, item):
        """
        item is sliced by shape
        :param item:
        :return: Tensor
        """
        start = 0
        end = int(self.handle_shape)
        if isinstance(item, slice):
            if item.start is not None:
                start = item.start
            if item.stop is not None:
                end = item.stop
            if not isinstance(start, int) or not isinstance(end, int):
                raise TypeError(f"slice input error.")
            if start < 0 or end > self.handle_shape or start >= end:
                raise ValueError(f"slice input error.")
            return _convert_python_data(slice_by_padding_shape(self.tensor_list, start, end))
        elif isinstance(item, int):
            if item < 0 or item > self.handle_shape:
                raise ValueError(f"slice input is out of tensor_list size.")
            return _convert_python_data(slice_by_padding_shape(self.tensor_list, item, item + 1))
        else:
            raise TypeError(f"slice input must be "
                            f"1.index -> int."
                            f"2.[start: end: step] -> [int: int: int].")

    def __str__(self):
        list_str = "Handle total size: " + str(self.total_padding_size) + "\n"
        index = 0
        for tensor in self.tensor_list:
            list_str = list_str + "Tensor[" + str(index) + "]: " + str(tensor.asnumpy()) + "\n"
            index += 1
        return list_str

    def slice_by_tensor_index(self, start=None, end=None):
        """
        item is sliced by tensor index
        :param start:
        :param end:
        :return: Tensor
        """
        index_start = 0
        index_end = len(self.tensor_list)
        if start is not None:
            index_start = start
        if end is not None:
            index_end = end
        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError(f"slice input error.")

        if start < 0 or end > len(self.tensor_list) or start >= end:
            raise ValueError(f"slice input error.")
        return _convert_python_data(slice_by_tensor_index(self.tensor_list, self.before_padding_sizes,
                                     self.after_padding_sizes, index_start, index_end))
