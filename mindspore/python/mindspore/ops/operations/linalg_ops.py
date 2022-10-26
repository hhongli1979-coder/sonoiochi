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

from mindspore.common import dtype as mstype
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
    Computes the LU decomposition of input matrix or matrices.

    Given a tensor `x` of whose inner-most 2 dimensions must form square matrices and has to be invertible, the outputs
    are two tensors 'lu' and 'p' which represent the results of the LU decomposition of input matrix or matrices.
    The first output 'lu' contains the lower triangular factor `L` and upper triangular factor `U`, and the second
    output 'p' represents a permutation matrix `P`.

    The relationship of input and output is as follows, where :math:`P_{mat}` denotes the permutation matrix of `P`.

    .. math::

        P_{mat} \times x = L \times U

    Args:
        output_idx_type (mindspore.dtype): The type of output `p`. Must be one of the following types: 
                                           mindspore.int32 or mindspore.int64.

    Inputs:
        - **x** (Tensor) -  A tensor of shape [..., M, M] whose inner-most 2 dimensions form matrices of size [M, M]
          and must be one of the following types: float32, float64, complex64, complex128.

    Outputs:
        - **lu** (Tensor) -  the same shape and data type as input `x`.
        - **p** (Tensor) -  the same data type as output_idx_type, the shape of `p` is [..., M].

    Raises:
        TypeError: If the type of output_idx_type is not one of the following dtype: int32, int64.
        TypeError: If the type of input is not one of the following dtype: float32, float64, complex64, complex128.
        ValueError: If the inner-most 2 dimensions of input can not form matrices.

    Supported Platforms:
        ``Ascend``  ``CPU``

    Examples:
        >>> from mindspore.ops.operations import linalg_ops as linalg
        >>> x_np = np.array([[[2.2, 3.1, 5.2], [4.3, 6.0, 1.4], [2.5, 1.4, 3.2]],
        ...                  [[4.6, 0.7, 1.1], [2.4, 3.1, 3.7], [5.5, 1.6, 1.7]]])
        >>> input_x = Tensor(x_np.astype(np.float32))
        >>> net = linalg.Lu(mstype.int32)
        >>> lu, p = net(input_x)
        >>> print(lu)
        [[[ 4.3         6.          1.4       ]
          [ 0.5813953  -2.088372    2.3860466 ]
          [ 0.5116279  -0.01447655  4.5182624 ]]
         [[ 5.5         1.6         1.7       ]
          [ 0.43636367  2.401818    2.9581819 ]
          [ 0.8363636  -0.26570782  0.46419388]]]
        >>> print(p)
        [[1 2 0]
         [2 1 0]]
    """

    @prim_attr_register
    def __init__(self, output_idx_type):
        self.add_prim_attr("cust_aicpu", self.name)
        self.init_prim_io_names(inputs=['input'], outputs=['lu', 'p'])
        Validator.check_type_name("output_idx_type", output_idx_type, [mstype.int32, mstype.int64], self.name)
        self.add_prim_attr('output_idx_type', output_idx_type)
