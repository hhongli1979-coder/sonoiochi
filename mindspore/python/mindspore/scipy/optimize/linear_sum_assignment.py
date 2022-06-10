# Copyright 2022 Huawei Technologies Co., Ltd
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
# ===========================================================================
from ...ops import prim_attr_register, Primitive
from ...common import dtype as mstype
from ..utils import _mstype_check, _dtype_check, _type_check
from ..._checkparam import Validator as validator


class LinearSumAssignment(Primitive):
    """Solve the linear sum assignment problem."""
    @prim_attr_register
    def __init__(self):
        super().__init__("LinearSumAssignment")
        self.init_prim_io_names(inputs=['cost_matrix', 'dimension_limit', 'maximize'], outputs=['row_ind', 'col_ind'])
        self.add_prim_attr("cust_aicpu", "mindspore_aicpu_kernels")


def linear_sum_assignment(cost_matrix, dimension_limit, maximize):
    """
    Solve the linear sum assignment problem.

    Args:
        cost_matrix: 2-D Input Tensor.
            The cost matrix of the bipartite graph.
        dimension_limit: 0-D Input Tensor.
            A scalar used to limit the actual size of the 1st dimension. Optimized for 
            padding scenes.
        maximize: 0-D Input bool Tensor.
            Calculates a maximum weight matching if true.

    Returns:
        1-D Output Tensors with 'row_indx' and 'col_idx'.An array of row indices and 
        one of corresponding column indices giving the optimal assignment.

    Supported Platforms:
        ``CPU`` ``AICPU``

     Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore.common import Tensor
        >>> from mindspore.scipy.optimize.linear_sum_assignment import linear_sum_assignment as lsap
        >>> cost_matrix = Tensor(np.array([[2, 3, 3], [3, 2, 3], [3, 3, 2]])).astype("float64")
        >>> dimension_limit = Tensor(3)
        >>> maximize = Tensor(False)
        >>> a, b = lsap(cost_matrix, dimension_limit, maximize)
        >>> print(a)
        [[0 1 2]]
        >>> print(b)
        [[0 1 2]]
    """
    func_name = 'linear_sum_assignment'
    _mstype_check(func_name, cost_matrix, mstype.tensor_type, 'cost_matrix')
    _mstype_check(func_name, dimension_limit, mstype.tensor_type, 'dimension_limit')
    _mstype_check(func_name, maximize, mstype.tensor_type, 'maximize')
    _dtype_check(func_name, cost_matrix, [mstype.float32, mstype.float64])
    _dtype_check(func_name, dimension_limit, [mstype.int64])
    _dtype_check(func_name, maximize, [mstype.bool_])

    solve = LinearSumAssignment()
    return solve(cost_matrix, dimension_limit, maximize)
