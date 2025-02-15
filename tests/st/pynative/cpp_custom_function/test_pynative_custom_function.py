# Copyright 2025 Huawei Technologies Co., Ltd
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
""" test_pynative_custom_function """

import mindspore
from mindspore import Tensor, context
from mindspore.ops import GradOperation
from tests.mark_utils import arg_mark
from mindspore.common._stub_tensor import _convert_stub


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_multi_output_op_custom_function():
    context.set_context(pynative_synchronize=True)
    x = Tensor(1.0)
    y = Tensor(2.0)

    def forward_fn(x, y):
        return mindspore._c_expression.multi_output_op(x, y)

    grad_ops = GradOperation(get_all=True)
    grad = grad_ops(forward_fn)(x, y)
    print(grad)
