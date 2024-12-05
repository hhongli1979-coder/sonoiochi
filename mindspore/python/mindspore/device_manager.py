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

"""Device manager interfaces."""

from mindspore._c_expression import DeviceManagerConf, DeviceContextManager

__all__ = ['set_device', 'set_deterministic']

def set_device(device_target, device_id=0):
    """
    Set device target and device id for running environment.

    Note:
        - The `device_target` must be set, there is no default value.

    Args:
        device_target (str): The target device to run, support "Ascend", "GPU", and "CPU".
        device_id (int): ID of the target device, the value must be in [0, device_num_per_host-1], Default: ``0`` .

    Examples:
        >>> import mindspore as ms
        >>> ms.set_device("Ascend", 1)
    """
    DeviceManagerConf.get_instance().set_device(device_target, device_id)

def set_deterministic(deterministic):
    """
    Whether to enable op run in deterministic mode.

    Args:
        deterministic (bool): Whether to enable op run in deterministic mode, Default:  ``false``.
    Examples:
        >>> import mindspore as ms
        >>> ms.set_deterministic(True)
    """
    # Check the configuration environment whether valid
    _check_runtime_conf_env_valid()
    if DeviceManagerConf.get_instance().is_deterministic_configured():
        raise RuntimeError("The 'mindspore.set_deterministic' can not be set repeatedly.")

    DeviceManagerConf.get_instance().set_deterministic(deterministic)

def _check_runtime_conf_env_valid():
    """
    Check whether the configuration environment of runtime is valid. If the environment is invalid, throw an exception.
    The two checks are as follows:
    1. Check the device must be initialized:
    The 'mindspore.set_device' is configured to indicate that the device has been initialized.
    2. Check the runtime cannot be initialized:
    The kernel on the device has been executed to indicate that the runtime has been initialized.
    """
    if not DeviceManagerConf.get_instance().is_device_enable():
        raise RuntimeError("The device has not been initialized, please set 'mindspore.set_device' first.")

    device_target = DeviceManagerConf.get_instance().get_device_target()
    device_context = DeviceContextManager.get_instance().get_device_context(device_target)
    if device_context is not None and device_context.initialized():
        raise RuntimeError("The runtime has been initialized, please set it before the kernel is executed."
                           "Suggest setting it as early as possible, but after the 'mindspore.set_device'.")
