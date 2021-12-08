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

    """Define the grad rules of math related operations."""
    import numpy as np
    from mindspore.common import dtype as mstype
    from mindspore.nn.layer import math
    from .. import functional as F
    from .. import operations as P
    from .._grad.grad_base import bprop_getters
    from .._grad.grad_math_ops import binop_grad_common
    from ..composite.multitype_ops.zeros_like_impl import zeros_like
    from ..operations import _grad_ops as G
    from ..primitive import constexpr
    from ..functional import broadcast_gradient_args

    transpose = P.Transpose()

    def igamma_grad(a, x, out, dout):
        """Grad definition for `Igamma` operation."""
        shape_ = P.Shape()
        igammagrada = P.IgammaGradA()
        lgamma = math.LGamma()
        log_ = P.Log()
        exp_ = P.Exp()
        reshape_ = P.Reshape()
        reduce_sum_ = P.ReduceSum()
        sa = shape_(a)
        sx = shape_(x)
        ra, rx = broadcast_gradient_args(sa, sx)
        partial_a = igammagrada(a, x)
        partial_x = exp_(-x + (a - 1) * log_(x) - lgamma(a))
        if ra != () or rx != ():
            return reshape_(reduce_sum_(partial_a * dout, ra), sa), reshape_(reduce_sum_(partial_x * dout, rx), sx)
        return reshape_(partial_a * dout, sa), reshape_(partial_x * dout, sx)
    @constexpr
    def _generate_perm(x_dim):
        perm = tuple(range(x_dim - 2))
        return perm

    @bprop_getters.register(P.Cdist)
    def get_bprop_cdist(self):
        """Generate bprop for Cdist"""
        input_grad = G.CdistGrad(p=self.p)

        def bprop(input_x, input_y, out, dout):
            dout_shape = F.shape(dout)
            dout_dim = len(dout_shape)
            dout_perm_part1 = _generate_perm(dout_dim)
            dout_perm_part2 = (dout_dim - 1, dout_dim - 2)
            dout_perm = dout_perm_part1 + dout_perm_part2
            out_perm = dout_perm
            dout_transpose = transpose(dout, dout_perm)
            out_transpose = transpose(out, out_perm)
            dx = input_grad(dout, input_x, input_y, out)
            dy = input_grad(dout_transpose, input_y, input_x, out_transpose)
            return dx, dy

        return bprop


    @bprop_getters.register(P.Lerp)
    def get_bprop_index_lerp(self):
        """Generate bprop for Lerp"""
        mul_op = P.Mul()
        sub_op = P.Sub()
        is_instance_op = P.IsInstance()

        def bprop(start, end, weight, out, dout):
            dout = F.cast(dout, mstype.float32)
            dstart = mul_op(dout, 1 - weight)
            dend = mul_op(dout, weight)
            dweight = mul_op(dout, sub_op(end, start))
            dstart, dend = binop_grad_common(start, end, dstart, dend)
            if is_instance_op(weight, mstype.number) is True:
                dweight = 0
            else:
                _, dweight = binop_grad_common(start, weight, dstart, dweight)
                dweight = F.cast(dweight, F.dtype(weight))
            dstart = F.cast(dstart, F.dtype(start))
            dend = F.cast(dend, F.dtype(end))
            return dstart, dend, dweight

        return bprop


    @bprop_getters.register(P.LpNorm)
    def get_bprop_lp_norm(self):
        """Grad definition for `LpNorm` operation."""
        p = self.p
        keep_dims = self.keep_dims
        axis = self.axis
        if isinstance(axis, int):
            axis = [axis]
        sign_op = P.Sign()
        abs_op = P.Abs()
        zeros_like_op = P.ZerosLike()
        expand_dims_op = P.ExpandDims()
        pow_op = P.Pow()

        def bprop(input_x, out, dout):
            if not keep_dims and input_x.shape != ():
                for i in axis:
                    dout = expand_dims_op(dout, i)
                    out = expand_dims_op(out, i)

            if p == 0:
                return (zeros_like_op(input_x),)
            if p == 1:
                return (dout * sign_op(input_x),)
            if p == 2:
                input_scaled = input_x
                scale_v = dout / out
            else:
                input_scaled = pow_op(abs_op(input_x), (p-2)) * input_x
                scale_v = dout / pow_op(out, (p-1))
            return (input_scaled * scale_v,)

        return bprop


    @bprop_getters.register(P.Erfinv)
    def get_bprop_erfinv(self):
        """Grad definition for `Erfinv` operation."""
        exp = P.Exp()
        square = P.Square()
        sqrt = P.Sqrt()
        cast = P.Cast()
        dtype = P.DType()

        def bprop(input_x, out, dout):
            root_pi_over_two = cast(sqrt(F.scalar_to_tensor(np.pi)) / 2, dtype(dout))
            dout_square = square(dout)
            dx = dout * root_pi_over_two * exp(dout_square)
            return (dx,)

        return bprop


    @bprop_getters.register(P.Trunc)
    def get_bprop_trunc(self):
        """Grad definition for `Trunc` operation."""

        def bprop(input_x, output_y, dout):
            bc_x = zeros_like(input_x)
            return (bc_x,)

        return bprop


    @bprop_getters.register(P.Ger)
    def get_bprop_ger(self):
        """Grad definition for 'Ger' operation"""
        transpose_op = P.Transpose()
        matmul = P.MatMul()
        expand_dims = P.ExpandDims()
        squeeze = P.Squeeze(1)

        def bprop(input_x, input_y, out, dout):
            dx = squeeze(matmul(dout, expand_dims(input_y, 1)))
            dy = squeeze(matmul(transpose_op(dout, (1, 0)), expand_dims(input_x, 1)))
            return dx, dy

        return bprop

    @bprop_getters.register(P.Igamma)
    def get_bprop_igamma(self):
        """Grad definition for `Igamma` operation."""
        shape_ = P.Shape()
        igammagrada = P.IgammaGradA()
        lgamma = math.LGamma()
        log_ = P.Log()
        exp_ = P.Exp()
        reshape_ = P.Reshape()
        reduce_sum_ = P.ReduceSum()
        def bprop(a, x, out, dout):
            sa = shape_(a)
            sx = shape_(x)
            ra, rx = broadcast_gradient_args(sa, sx)
            partial_a = igammagrada(a, x)
            partial_x = exp_(-x + (a - 1) * log_(x) - lgamma(a))
            if ra != () or rx != ():
                return reshape_(reduce_sum_(partial_a * dout, ra), sa), reshape_(reduce_sum_(partial_x * dout, rx), sx)
            return reshape_(partial_a * dout, sa), reshape_(partial_x * dout, sx)

        return bprop

    @bprop_getters.register(P.Igammac)
    def get_bprop_igammac(self):
        """Grad definition for `Igammac` operation."""
        neg_ = P.Neg()
        def bprop(a, x, out, dout):
            igamma_grad_a, igamma_grad_x = igamma_grad(a, x, out, dout)
            return neg_(igamma_grad_a), neg_(igamma_grad_x)

        return bprop
