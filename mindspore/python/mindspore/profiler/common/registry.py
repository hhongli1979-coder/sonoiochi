# Copyright 2020-2024 Huawei Technologies Co., Ltd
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
"""Common registry."""
from typing import Any, Dict


class Register:
    """
    Common register class
    """
    def __init__(self, name: str) -> None:
        self.module_dict: Dict[str, Any] = dict()
        self.name: str = name

    def register_module(self, name: str):
        """ registers module decorator."""
        def decorator(target: Any) -> Any:
            model_name = target.__name__
            if name in self.module_dict:
                raise Exception(f'{model_name} already registered with name: {name}')

            self.module_dict[name] = target
            return target

        return decorator

    @property
    def modules(self) -> Dict[str, Any]:
        """ get all registered modules """
        return self.module_dict

# Register profilers for different platforms
PROFILERS = Register('PROFILERS')
