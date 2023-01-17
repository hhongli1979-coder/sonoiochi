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

from mindspore.ops.operations import _sequence_ops as seq
from mindspore.ops._grad.grad_base import bprop_getters
from mindspore.ops.composite.multitype_ops.zeros_like_impl import zeros_like
from mindspore.ops.primitive import Primitive

@bprop_getters.register(seq.SequenceLen)
def get_bprop_sequence_len(self):

    def bprop(x, out, dout):
        return (zeros_like(x),)

    return bprop

@bprop_getters.register(seq.MakeRange)
def get_bprop_range(self):

    def bprop(start, limit, delta, out, dout):
        return (zeros_like(start), zeros_like(limit), zeros_like(delta))

    return bprop


@bprop_getters.register(seq.SequenceCount)
def get_bprop_count(self):
    """Generate bprop for SequenceCount"""

    def bprop(x, y, out, dout):
        return (zeros_like(x), zeros_like(y))

    return bprop


@bprop_getters.register(seq.SequenceIndex)
def get_bprop_count(self):
    """Generate bprop for SequenceIndex"""

    def bprop(x, y, out, dout):
        return (zeros_like(x), zeros_like(y))

    return bprop


@bprop_getters.register(seq.SequenceAdd)
def get_bprop_sequence_add(self):
    """Generate bprop for SequenceAdd
    
    x = [(1,2,),(3,4)]
    y = sequence_add(x)
    out_offset = seq.SequenceAddOffset()(x) = (0, 2)
    """

    def bprop(x, y, out, dout):
        out_offset = seq.SequenceAddOffset()(x, y)
        dx = seq.SequenceSlice()(dout, out_offset[0], len(x), 1)
        dy = seq.SequenceSlice()(dout, out_offset[1], len(x) + len(y), 1)

        return (dx, dy)

    return bprop


@bprop_getters.register(seq.SequenceMul)
def get_bprop_count(self):
    """Generate bprop for SequenceMul"""
    tuple_set_item = Primitive("TupleSetItem")

    def bprop(x, y, out, dout):
        dx = x
        for i in range(len(x)):
            dx = tuple_set_item(dx, i, dout[i])
        return (dx, zeros_like(y))

    return bprop


@bprop_getters.register(seq.SequenceSlice)
def get_bprop_slice(self):
    """Generate bprop for SequenceSlice"""

    def bprop(x, start, stop, step, out, dout):
        dx = seq.SequenceSliceGrad()(dout, x, start, stop, step)
        return (dx, zeros_like(start), zeros_like(stop), zeros_like(step))

    return bprop


@bprop_getters.register("TupleSetItem")
@bprop_getters.register("ListSetItem")
def get_bprop_setitem(self):
    tuple_setitem = Primitive('TupleSetItem')
    """Generate bprop for SequenceSetItem"""
    def bprop(x, idx, value, out, dout):
        d_x = tuple_setitem(dout, idx, 0)
        d_value = dout[idx]
        d_idx = 0
        return d_x, zeros_like(d_idx), d_value

    return bprop
