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
# ============================================================================

"""Operators for linalg."""

from ..._checkparam import Validator
from ..primitive import Primitive, prim_attr_register


class Geqrf(Primitive):
    r"""
    Geqrf is a low-level function for computing QR decompositions. This function returns two tensors
    (y, tau).


    Computes a QR decomposition of `x`. Both `Q` and `R` matrices are stored in the same output tensor `y`.
    The elements of `R` are stored on and above the diagonal.
    Elementary reflectors (or Householder vectors) implicitly defining matrix `Q` are stored below the diagonal.


    Inputs:
        - **x** (Tensor) - Tensor of shape :math:`(m, n)`, input must be a two-dimensional matrix,
          with dtype of float32, float64.

    Outputs:
        - **y** (Tensor) - Tensor of shape :math:`(m, n)`, has the same dtype as the `x`.
        - **tau** (Tensor) - Tensor of shape :math:`(p,)` and :math:`p = min(m, n)`, has the same dtype as the `x`.

    Raises:
        TypeError: If `x` is not a Tensor.
        TypeError: If the dtype of `x` is neither float32, float64.
        ValueError: If `x` dimension is not equal to 2

    Supported Platforms:
        ``Ascend`` ``CPU``

    Examples:
        >>> from mindspore.ops.operations import linalg_ops as linalg
        >>> input_x = Tensor(np.array([[-2.0, -1.0], [1.0, 2.0]]).astype(np.float32))
        >>> geqrf = linalg.Geqrf()
        >>> y, tau = geqrf(input_x)
        >>> print(y)
        [[ 2.236068   1.7888544]
         [-0.236068   1.3416407]]
        >>> print(tau)
        [1.8944271 0.       ]
    """

    @prim_attr_register
    def __init__(self):
        """Initialize Geqrf"""
        self.init_prim_io_names(inputs=['x'], outputs=['y', 'tau'])


class Svd(Primitive):
    """
    Refer to :func:`mindspore.ops.svd` for more detail.

    Args:
        full_matrices (bool, optional): If true, compute full-sized :math:`U` and :math:`V`. If false, compute
                                        only the leading P singular vectors. P is the minimum of M and N.
                                        M, N is the row, col of the input matrix. Default: False.
        compute_uv (bool, optional): If true, compute the left and right singular vectors.
                                     If false, compute only the singular values. Default: True.

    Inputs:
        - **a**  (Tensor): Tensor of the matrices to be decomposed. The shape should be :math:`(*, M, N)`.

    Outputs:
        - **s**  (Tensor) - Singular values. The shape is :math:`(*, P)`.
        - **u**  (Tensor) - Left singular vectors. If compute_uv is False, u will be an empty tensor.
          The shape is :math:`(*, M, P)`. If full_matrices is True, the shape will be :math:`(*, M, M)`.
        - **v**  (Tensor) - Right singular vectors. If compute_uv is False, v will be an empty tensor.
          The shape is :math:`(*, P, N)`. If full_matrices is True, the shape will be :math:`(*, N, N)`.

    Raises:
        TypeError: If full_matrices or compute_uv is not the type of bool.
        TypeError: If the rank of input less than 2.
        TypeError: If the type of input is not one of the following dtype: mstype.float32, mstype.float64.

    Supported Platforms:
        ``GPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor, set_context
        >>> from mindspore.ops.operations import linalg_ops as linalg
        >>> set_context(device_target="CPU")
        >>> svd = linalg.Svd(full_matrices=True, compute_uv=True)
        >>> a = Tensor(np.array([[1, 2], [-4, -5], [2, 1]]).astype(np.float32))
        >>> s, u, v = svd(a)
        >>> print(s)
        [7.0652843 1.040081 ]
        >>> print(u)
        [[ 0.30821905 -0.48819482 0.81649697]
         [-0.90613353  0.11070572 0.40824813]
         [ 0.2896955   0.8656849  0.4082479 ]]
        >>> print(v)
        [[ 0.63863593 0.769509  ]
         [ 0.769509  -0.63863593]]
    """

    @prim_attr_register
    def __init__(self, full_matrices=False, compute_uv=True):
        super().__init__(name="Svd")
        self.init_prim_io_names(inputs=['a'], outputs=['s', 'u', 'v'])
        self.full_matrices = Validator.check_value_type("full_matrices", full_matrices, [bool], self.name)
        self.compute_uv = Validator.check_value_type("compute_uv", compute_uv, [bool], self.name)
        self.add_prim_attr('full_matrices', self.full_matrices)
        self.add_prim_attr('compute_uv', self.compute_uv)




class Lu(Primitive):
    
    r"""
    Given a tensor A of shape[...,M,M],the out put is a tuple with A's LU  and its permutation matrix.
    The input is a tensor of shape [..., M, M] whose inner-most 2 dimensions form square matricesand has to be invertible.

    The output consists of two tensors ,LU and P,containing the LU decomposition of all input submatrices . 
     
    LU encodes the lower triangular and upper triangular factors.
    For each input submatrix of shape [M, M], L is a lower triangular matrix of shape [M, M] with unit diagonal 
    whose entries correspond to the strictly lower triangular part of LU.
    U is a upper triangular matrix of shape [M, M] whose entries correspond to the upper triangular part,
    including the diagonal, of LU.

    P represents a permutation matrix encoded as a list of indices each between 0 and M-1, inclusive. 
    If P_mat denotes the permutation matrix corresponding to P, then the L, U and P satisfies P_mat * input = L * U.

    Args:
       output_idx_type (int): An optional DType from: DT_INT32, DT_INT64. Default: DT_INT32
      
       
       

    Inputs:
        - **x** (Tensor) -  A tensor of shape [..., M, M] whose inner-most 2 dimensions form matrices of size [M, M]
          and must be one of the following types: float64, float32, half, complex64, complex128. 
                           
          

    Outputs:
        - **lu** (Tensor) -  the same shape and data type as input `x`.
        - **p
** (Tensor) –  the same data type as output_idx_type and the shape of input is [..., M, M],then the shape of
          p is [..., M].
      


    Raises:
       
        None
       

    Supported Platforms:
        ``Ascend``  ``CPU``

    Examples:
       >>>A = torch.randn(2, 3, 3)
       >>>A_LU, pivots = torch.lu(A)
       >>>A_LU
       tensor([[[ 1.3506,  2.5558, -0.0816],
         [ 0.1684,  1.1551,  0.1940],
         [ 0.1193,  0.6189, -0.5497]],

        [[ 0.4526,  1.2526, -0.3285],
         [-0.7988,  0.7175, -0.9701],
         [ 0.2634, -0.9255, -0.3459]]])

       >>>pivots
       tensor([[ 3,  3,  3],
        [ 3,  3,  3]], dtype=torch.int32)
       >>>A_LU, pivots, info = torch.lu(A, get_infos=True)
       >>>if info.nonzero().size(0) == 0:
       ...print('LU factorization succeeded for all samples!')
       LU factorization succeeded for all samples!
    """
    @prim_attr_register
    def __init__(self, output_idx_type):
        super().__init__(name="Lu")
        self.add_prim_attr("cust_aicpu", self.name)
        self.init_prim_io_names(inputs=['input'], outputs=['lu', 'p'])
        validator.check_type_name("output_idx_type", output_idx_type, [mstype.int32, mstype.int64], self.name)
        self.add_prim_attr('output_idx_type', output_idx_type)