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

"""Hardware device interfaces."""
from mindspore._c_expression import MSContext, DeviceManagerConf
from mindspore import log as logger
from mindspore import device_manager

try:
    from ._cpu import _HalCPU
    CPU_AVAILABLE = True
except ImportError:
    pass

_context_handle = MSContext.get_instance()

hal_instances = {}
valid_targets = ["CPU"]
# Create hal instance as soon as module is imported.
for target in valid_targets:
    if _context_handle.is_pkg_support_device(target):
        if target == "CPU" and CPU_AVAILABLE:
            hal_instances["CPU"] = _HalCPU()
        else:
            pass

def is_available():
    """
    Returns whether specified backend is available.
    All dependent libraries should be successfully loaded if this backend is available.

    Args:
        device_target (str): The device name of backend, should be one of "CPU", "GPU" and "Ascend".

    Returns:
        Bool, whether the specified backend is available for this MindSpore package.

    Examples:
        >>> import mindspore as ms
        >>> device_target = ms.context.get_context("device_target")
        >>> print(ms.hal.is_available(device_target))
        True
    """
    device_manager.check_runtime_conf_env_valid()
    device_target = DeviceManagerConf.get_instance().get_device_target()
    if device_target not in valid_targets:
        raise ValueError(f"For 'hal.is_available', the argument 'device_target' must be one of "
                         f"{valid_targets}, but got {device_target}.")

    # MindSpore will try to load plugins in "import mindspore", and availability status will be stored.
    if not _context_handle.is_pkg_support_device(device_target):
        logger.warning(f"Backend {device_target} is not available.")
        load_plugin_error = _context_handle.load_plugin_error()
        if load_plugin_error != "":
            logger.warning(f"Here's error when loading plugin for MindSpore package."
                           f"Error message: {load_plugin_error}")
        return False
    return True


def device_count():
    """
    Returns device count of specified backend.

    Note:
        If `device_target` is not specified, get the device count of the current backend set by context.
        For CPU backend, this method always returns 1.

    Args:
        device_target (str, optional): The device name of backend, should be one of "CPU", "GPU" and "Ascend".

    Returns:
        int.

    Examples:
        >>> import mindspore as ms
        >>> device_target = ms.context.get_context("device_target")
        >>> print(ms.hal.device_count(device_target))
    """
    device_manager.check_runtime_conf_env_valid()
    device_target = DeviceManagerConf.get_instance().get_device_target()
    hal_instance = hal_instances.get(device_target)
    if hal_instance is None:
        raise RuntimeError(f"device_target {device_target} not exist.")
    return hal_instance.device_count()
