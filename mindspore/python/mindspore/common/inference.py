# This is the Python adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
#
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
"""Providing interface api."""

from mindspore import Parameter
from mindspore import Tensor
from mindspore._c_expression import _swap_kv_cache, _stride_slice_cache


def swap_kv_cache(host: Parameter, device: Parameter, block_mapping: Tensor, device_to_host: bool):
    """
    Copy the data in K&V cache parameter from host to device or from device host according to the block_mapping tensor.

    Args:
        host (Parameter): The data of host parameter should be placed in host address.
        device (Parameter): The data of device parameter should be placed in device address, eg: Ascend.
        block_mapping (Tensor): The dimension of block_mapping must be 2D (2, n). Each pair data in block_mapping
            represents the block index for copying from src parameter to dst parameter.
        device_to_host (bool): If device_to_host is True, copy data from device parameter to host parameter.
            If device_to_host is False, copy data from host parameter to device parameter.
    """
    if not isinstance(host, Parameter):
        raise TypeError("host should be instance of MindSpore Parameter but got {}".format(host))
    if not isinstance(device, Parameter):
        raise TypeError("device should be instance of MindSpore Parameter but got {}".format(device))
    if not isinstance(block_mapping, Tensor):
        raise TypeError("block_mapping should be instance of MindSpore Tensor but got {}".format(block_mapping))
    if len(block_mapping.shape) != 2 and block_mapping.shape[0] != 2:
        raise RuntimeError("block_mapping should be 2D Tensor, and the first dimension of block_mapping should be 2.")
    if not isinstance(device_to_host, bool):
        raise TypeError("device_to_host should be instance of bool but got {}".format(device_to_host))
    _swap_kv_cache(host, device, block_mapping, device_to_host)


def stride_slice_cache(device, begin, end, dst_index, batch_index):
    _stride_slice_cache(device, begin, end, dst_index, batch_index)
