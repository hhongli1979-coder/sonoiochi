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

"""Generate bprop for quantization aware ops"""

from mindspore.ops import operations as P
from mindspore.ops._grad.grad_base import bprop_getters
from mindspore.ops.composite.multitype_ops.zeros_like_impl import zeros_like
from mindspore import context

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


@bprop_getters.register(P.SequenceGetItem)
def get_sequence_get_item(self):

    def bprop(x, index, out, dout):
        return (P.SequenceGetItem(zeros_like(x), index, out), zeros_like(index))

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
