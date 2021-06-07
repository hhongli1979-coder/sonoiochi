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
"""
The module audio.transforms is inherited from _c_dataengine.
"""
import numbers
import numpy as np
import mindspore._c_dataengine as cde
from .validators import check_magphase
from ..transforms.c_transforms import TensorOperation


class MagphaseOperation(TensorOperation):
    """
    Separate a complex-valued spectrogram with shape `(..., 2)` into its magnitude and phase.

    Args:
        power (float): Power of the norm. (Default: `1.0`)

    Returns:
        Tensor: The magnitude and phase of the complex tensor

    TypeError - If power is not float

    Examples:
        >>> a = np.array([41, 67, 34, 0, 69, 24, 78, 58]).reshape(4, 2).astype("double")
        >>>#[[41, 67]
        >>># [34, 0]
        >>># [69, 24]
        >>># [78, 58]]
        >>> magpahse_window = audio.MagphaseOperation(power=1.0)
        >>> b = magpahse_window(a)
        >>> #[[78.54934755  1.02164342]
        >>> # [34.          0.        ]
        >>> # [73.05477397  0.33473684]
        >>> # [97.20082304  0.63938591]]
    """

<<<<<<< HEAD

=======
    # 函数装饰器，用于校验 example 的入参是否符合预期
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    @check_magphase
    def __init__(self, power=1.0):
        self.power = power


<<<<<<< HEAD

    def parse(self):

=======
    # parse 函数必须要重写，用于返回一个中间表示类 ExampleOperation
    def parse(self):
        # cde.ExampleOperation 为上述 pybind 文件编译后导出的接口
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
        return cde.MagphaseOperation(self.power)