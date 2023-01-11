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

"""grad_sequence_ops"""

from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops._grad.grad_base import bprop_getters
from mindspore.ops.composite.multitype_ops.zeros_like_impl import zeros_like

@bprop_getters.register(P.SequenceLen)
def get_bprop_sequence_len(self):

    def bprop(x, out, dout):
        return (zeros_like(x),)

    return bprop

@bprop_getters.register(P.MakeRange)
def get_bprop_range(self):

    def bprop(start, limit, delta, out, dout):
        return (zeros_like(start), zeros_like(limit), zeros_like(delta))

    return bprop


@bprop_getters.register(P.SequenceCount)
def get_bprop_count(self):
    """Generate bprop for SequenceCount"""

    def bprop(x, y, out, dout):
        return (zeros_like(x), zeros_like(y))

    return bprop


@bprop_getters.register(P.SequenceIndex)
def get_bprop_count(self):
    """Generate bprop for SequenceIndex"""

    def bprop(x, y, out, dout):
        return (zeros_like(x), zeros_like(y))

    return bprop


@bprop_getters.register(P.SequenceMul)
def get_bprop_count(self):
    """Generate bprop for SequenceMul"""

    def bprop(x, y, out, dout):
        return (zeros_like(x), zeros_like(y))

    return bprop


@bprop_getters.register(P.RealMakeTuple)
def get_bprop_count(self):
    """Generate bprop for RealMakeTuple"""

    def bprop(x, out, dout):
        return (dout[0],)


@bprop_getters.register(P.SequenceAdd)
def get_bprop_sequence_add(self):
    """Generate bprop for SequenceAdd
    
    x = [(1,2,),(3,4)]
    y = sequence_add(x)
    out_offset = P.SequenceAddOffset()(x) = (0, 2)
    """

    def bprop(x, out, dout):
        input_nums = len(x)
        out_offset = P.SequenceAddOffset()(x)
        input_shapes = ()
        # 一定是tuple，但是得判断是否是dynamicshape？
        if isinstance(out_offset, tuple):
            for i in range(input_nums):
                input_shapes = input_shapes + x[i]
        else:
            # # for dynamic shape
            # for i in range(input_nums):
            #     input_shapes = input_shapes + (dyn_shape_op(x[i]),)
            pass

        # x一定是List[Tuple, Tuple] 或者 Tuple[Tuple, Tuple]
        if isinstance(x, list):
            dx = []
            for i in range(input_nums):
                # 用的是SequenceSlice
                slice_out = P.SequenceSlice()(dout, out_offset[i], input_shapes[i])
                dx = dx + [slice_out,]

        return (dx,)

    return bprop


@bprop_getters.register(P.SequenceSlice)
def get_bprop_slice(self):
    """Generate bprop for SequenceSlice"""

    def bprop(x, begin, size, out, dout):
        dx = P.SequenceSliceGrad()(dout, x, begin, size)
        return (dx, zeros_like(begin), zeros_like(size))

    return bprop


@bprop_getters.register(P.SequenceSetItem)
def get_bprop_setitem(self):
    """Generate bprop for SequenceSetItem"""
    def bprop(x, value, idx, out, dout):
        d_x = P.SequenceSetItem(dout, 0, idx)
        d_value = P.SequenceGetItem(dout, idx)
        d_idx = 0
        return (d_x, d_value, d_idx)

    return bprop