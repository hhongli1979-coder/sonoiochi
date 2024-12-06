'''
Author: hlj hulongjie1@huawei.com
Date: 2024-12-06 11:27:04
LastEditors: hlj hulongjie1@huawei.com
LastEditTime: 2024-12-06 11:28:40
FilePath: /demo/mindspore/mindspore/python/mindspore/device_context/cpu/__init__.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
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

"""
The CPU encapsulates interfaces for device management, flow management, and event management.
MindSpore abstracts the preceding modules from different backends and allows users to schedule hardware
resources at the Python layer. Currently, these interfaces take effect only in PyNative mode.
"""

from mindspore.device_context.cpu.device import is_initialized, is_available, device_count

__all__ = [
    "is_initialized", "is_available", "device_count"
]

__all__.sort()
