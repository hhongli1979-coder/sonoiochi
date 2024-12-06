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

"""Executor manager interfaces."""
from mindspore._c_expression import RuntimeConf
from mindspore._c_expression import DeviceManagerConf, DeviceContextManager

def launch_blocking():
    """
    Control the execution mode of device operations.

    Note:
        - No parameters are required.
        - By default, operations are executed asynchronously.
        - Calling this function enables synchronous execution.

    Examples:
        >>> import mindspore.runtime as rt
        >>> rt.launch_blocking()
    """
    device_manager._check_runtime_conf_env_valid()
    if RuntimeConf.get_instance().is_launch_blocking():
        raise RuntimeError("The 'mindspore.runtime.launch_blocking()' cannot be set repeatedly.")
    return RuntimeConf.get_instance().launch_blocking()
