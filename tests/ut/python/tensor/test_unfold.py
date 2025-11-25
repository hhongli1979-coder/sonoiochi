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
from mindspore import Tensor, mint, ops

tensor_1d = mint.arange(1, 8)
tensor_2d = mint.arange(1, 25).view((4, 6))

def test_1d_tensor_unfold():
    unfolded_tensor_by_0_2_1 = Tensor([[1, 2],
                                       [2, 3],
                                       [3, 4],
                                       [4, 5],
                                       [5, 6],
                                       [6, 7]])
    unfolded_tensor_by_0_2_2 = Tensor([[1, 2],
                                       [3, 4],
                                       [5, 6]])
    unfolded_tensor_by_0_4_2 = Tensor([[1, 2, 3, 4],
                                       [3, 4, 5, 6]])
    assert ops.equal(tensor_1d.unfold(0, 2, 1), unfolded_tensor_by_0_2_1).all().asnumpy()
    assert ops.equal(tensor_1d.unfold(0, 2, 2), unfolded_tensor_by_0_2_2).all().asnumpy()
    assert ops.equal(tensor_1d.unfold(0, 4, 2), unfolded_tensor_by_0_4_2).all().asnumpy()

def test_2d_tensor_unfold():
    unfolded_tensor_by_0_3_2 = Tensor([[[ 1,  7, 13],
                                        [ 2,  8, 14],
                                        [ 3,  9, 15],
                                        [ 4, 10, 16],
                                        [ 5, 11, 17],
                                        [ 6, 12, 18]]])
    unfolded_tensor_by_1_3_2 = Tensor([[[ 1,  2,  3],
                                        [ 3,  4,  5]],
                                       [[ 7,  8,  9],
                                        [ 9, 10, 11]],
                                       [[13, 14, 15],
                                        [15, 16, 17]],
                                       [[19, 20, 21],
                                        [21, 22, 23]]])
    assert ops.equal(tensor_2d.unfold(0, 3, 2), unfolded_tensor_by_0_3_2).all().asnumpy()
    assert ops.equal(tensor_2d.unfold(1, 3, 2), unfolded_tensor_by_1_3_2).all().asnumpy()

