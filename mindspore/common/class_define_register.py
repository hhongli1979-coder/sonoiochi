# Copyright 2020 Huawei Technologies Co., Ltd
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

"""Registry the class define."""

from collections import UserDict


class Registry(UserDict):
    """Registry class define."""

    def register(self, key, obj):
        if not isinstance(key, str):
            raise ValueError("When register class define, the 'key' only support 'str'.")
        self[key] = obj

    def get(self, key):
        """Get the class define by str."""
        if not isinstance(key, str):
            raise ValueError("The key to get class define must be string.")
        try:
            return self[key]
        except KeyError:
            raise ValueError(f"The class '{key}' is not registered.")


class_define_registry = Registry()
