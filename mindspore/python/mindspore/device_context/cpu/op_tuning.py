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

"""Op tuning interfaces."""

from mindspore._c_expression import CPUOpTuningConf

def threads_num(num):
    """
    Set the threads number of CPU kernel used.

    Args:
        num (int): The threads number of CPU kernel used. Default: ``25``.

    Examples:
        >>> import mindspore as ms
        >>> ms.set_device("Ascend", 1)
        >>> ms.device_context.cpu.op_tuning.threads_num(10)
    """
    if num < 0:
        raise ValueError("The num of thread must bigger than or equal to 0.")
    return CPUOpTuningConf.get_instance().set_threads_num(num)
