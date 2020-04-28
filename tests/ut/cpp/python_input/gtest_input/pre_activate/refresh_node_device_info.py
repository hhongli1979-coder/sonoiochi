# Copyright 2019 Huawei Technologies Co., Ltd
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
from mindspore.ops import Primitive
import mindspore as ms
from mindspore.ops import operations as P

add = P.TensorAdd()
cast = P.Cast()
make_tuple = Primitive('make_tuple')


class FnDict:
    def __init__(self):
        self.fnDict = {}

    def __call__(self, fn):
        self.fnDict[fn.__name__] = fn

    def __getitem__(self, name):
        return self.fnDict[name]


def test_refresh_parameter_dtype(tag):
    fns = FnDict()

    @fns
    def before(x, y, z):
        cast_x = cast(x, ms.float32)
        cast_y_1 = cast(y, ms.float32)
        cast_y_2 = cast(y, ms.int32)
        cast_y_3 = cast(y, ms.int32)
        cast_z_1 = cast(z, ms.float32)
        cast_z_2 = cast(z, ms.int32)
        cast_z_3 = cast(z, ms.int32)
        return cast_x, cast_y_1, cast_y_2, cast_y_3, cast_z_1, cast_z_2, cast_z_3

    @fns
    def after(x, y, z):
        cast_y_1 = cast(y)
        cast_y_2 = cast(y)
        cast_y_3 = cast(y)
        cast_z_1 = cast(z)
        cast_z_2 = cast(z)
        cast_z_3 = cast(z)
        return make_tuple(make_tuple(x, cast_y_1, cast_y_2, cast_y_3, cast_z_1, cast_z_2, cast_z_3))

    return fns[tag]
