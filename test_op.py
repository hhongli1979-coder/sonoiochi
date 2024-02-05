# Copyright 2023 Huawei Technologies Co., Ltd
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
import numpy as np
import mindspore
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=False)

"""_summary_

How to run this:
python test_op.py
"""


class Net(nn.Cell):
    def __init__(self, n_pos, eod_token_id, n_step):
        super(Net, self).__init__()
        self.mask = P.GenerateEodMask(n_pos, eod_token_id=eod_token_id, n_step=n_step)

    def construct(self, tensor):
        return self.mask(tensor)


def test_generate_eod_mask_support_dtype(data, element_pos, bit_pos, n_step):
    """
    Feature: Test GenerateEodMask.
    Description: Test multi dtype inputs
    Expectation: Successful graph compilation.
    """

    net = Net(n_pos=element_pos, eod_token_id=bit_pos, n_step=n_step)
    out = net(data)
    return out

def test_generate_eod_mask_on_step(data, element_pos, bit_pos, n_step):
    """
    Feature: Test GenerateEodMask.
    Description: Test multi dtype inputs
    Expectation: Successful graph compilation.
    """

    net = Net(n_pos=element_pos, eod_token_id=bit_pos, n_step=n_step)
    for i in range(10):
        out = net(data)
        print(f"loop {i} the output is:", out)

def test_generate_eod_on_each_bit(data):
    """
    Feature: Test GenerateEodMask.
    Description: Test multi dtype inputs
    Expectation: Successful graph compilation.
    """
    print(f"source output is: {data}")
    for i in range(32):
        output = test_generate_eod_mask_support_dtype(data, element_pos=0, bit_pos=i, n_step=-1)
        print(f"--->output at {i} bit is {output}")


x = [[1.192e-07, 0.1, 3, 4, 0, 6, 7, 8]]#, [1, 0, 3, 0, 0, 6, 7, 0]]


print("*"* 10 + " start to test fp16 dtype" + '*'* 20)
test_data = Tensor(x, dtype=mindspore.float16)
print("-->mindspore input is:", test_data)
# step1: 对输入的数据fp16类型的第1个元素0.1的第14位进行翻转，
res2 = test_generate_eod_mask_support_dtype(test_data, element_pos=1, bit_pos=14, n_step=1)
print("-->mindspore output is:", res2)

print()
print()


print("*"* 10 + " start to test fp32 dtype")
test_data = Tensor(x, dtype=mindspore.float32)
print("-->mindspore input is:", test_data)
# step2: 对输入的数据fp32类型的第1个元素的第35位进行翻转，
res2 = test_generate_eod_mask_support_dtype(test_data, element_pos=1, bit_pos=35, n_step=1)
print("-->mindspore output is:", res2)

print()
print()

print("*"* 10 + " start to test fp32 dtype")
# step3: 对输入的数据fp16类型的3个元素的，在算子执行的第10步开始翻转
test_data = Tensor(x, dtype=mindspore.float32)
print("*"* 10 + " start to test the n_step")
print("-->mindspore input is:", test_data)
test_generate_eod_mask_on_step(test_data, element_pos=3, bit_pos=14, n_step=6)


test_data = Tensor([[0.1]], dtype=mindspore.float32)
test_generate_eod_on_each_bit(test_data)
