# Copyright 2021 Huawei Technologies Co., Ltd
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

"""sparse_ops"""
import numpy as np
from ...common import dtype as mstype
from .._grad.grad_base import bprop_getters
from .. import operations as P
from .. import functional as F
from mindspore import Tensor

@bprop_getters.register(P.SparseReorder)
def get_bprop_sparse_reorder(self):

    """Gradients for the SparseReorder op.

    Args:
    op: the SparseReorder op
    unused_output_indices_grad: the incoming gradients of the output indices
    output_values_grad: the incoming gradients of the output values

    Returns:
    Gradient for each of the 3 input tensors:
        (input_indices, input_values, input_shape)
    The gradients for input_indices and input_shape is None.
    """
    sparse_reorder_op = P.SparseReorder()
    def _inverted_permutation(output,num,orgin):
        dic = [x for x in range(num)]
        inverted_permutation = [0] * num
        for i in dic:
            inverted_permutation[i] = output.index(orgin[i])
        # for i in orgin:
        #     inverted_permutation[dic[output.index(i)]] = i       
        return inverted_permutation    
    
    def bprop(indices, values, shape, out, dout):  
        num_entries =  F.shape(indices)[0]
        start = Tensor(0, dtype=mstype.int32)
        limit = Tensor(num_entries,dtype=mstype.int32)
        delta =Tensor(1, dtype=mstype.int32)
        entry_indices = F.tensor_range(start, limit, delta)
        output = sparse_reorder_op(indices,entry_indices,shape)    
        inverted_permutation = _inverted_permutation(output[1],num_entries,entry_indices)     
        axis = 0
        print(dout)
        return None,F.gather(dout[1],inverted_permutation,axis), None
        
    return bprop

 
 
 
 
 

  

