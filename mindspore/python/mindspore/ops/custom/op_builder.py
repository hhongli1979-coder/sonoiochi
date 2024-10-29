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

"""CustomOpBuilder"""

import os
from abc import ABC, abstractmethod
import mindspore
from mindspore._c_expression import ApiTensor, Tensor
from ._op_compiler import load


class _CustomOpRunner:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args):
        inputs = tuple(ApiTensor(arg) if isinstance(arg, Tensor) else arg for arg in args)
        ret = self.func(*inputs)
        return ret.unpack()


class _CustomOpMuduleWrapper:
    def __init__(self, module):
        self.module = module

    def __getattr__(self, name):
        if name not in self.__dict__:
            self.__dict__[name] = _CustomOpRunner(getattr(self.module, name))
        return self.__dict__[name]


class CustomOpBuilder(ABC):
    _mindspore_path = None
    _loaded_ops = {}

    def __init__(self, name):
        self.name = name
        if __class__._mindspore_path is None:
            __class__._mindspore_path = os.path.dirname(os.path.abspath(mindspore.__file__))

    @abstractmethod
    def sources(self):
        ...

    def include_paths(self):
        include_list = []
        include_list.append(os.path.join(__class__._mindspore_path, "include"))
        include_list.append(os.path.join(__class__._mindspore_path, "include", "third_party"))
        return include_list

    def cxx_args(self):
        args = ['-fstack-protector-all', '-Wl,-z,relro,-z,now,-z,noexecstack', '-fPIC', '-pie',
                '-Wl,--disable-new-dtags,--rpath', '-s']
        return args

    def extra_ldflags(self):
        flags = [
            '-L' + os.path.join(__class__._mindspore_path, 'lib'),
            '-lmindspore_core',
            '-lmindspore_backend'
        ]
        return flags

    def load(self, verbose=True):
        if self.name in __class__._loaded_ops:
            return __class__._loaded_ops[self.name]

        op_module = load(name=self.name,
                         sources=self.sources(),
                         extra_include_paths=self.include_paths(),
                         extra_cflags=self.cxx_args(),
                         extra_ldflags=self.extra_ldflags(),
                         verbose=verbose)
        mod = __class__._loaded_ops[self.name] = _CustomOpMuduleWrapper(op_module)
        return mod
