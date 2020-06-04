# Copyright 2020 Huawei Technologies Co., Ltd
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
"""composite ops"""
import mindspore.common.dtype as DT
import mindspore.context as context
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
from mindspore.ops.primitive import constexpr
from mindspore._extends import cell_attr_register
from mindspore.common.initializer import initializer
from mindspore.communication.management import get_group_size, get_rank
from mindspore.communication import management
from mindspore._checkparam import check_int_positive
from mindspore.ops.composite.multitype_ops.zeros_like_impl import zeros_like
from mindspore.ops.operations import _grad_ops as G
from ..cell import Cell, Composite
from ..._checkparam import ParamValidator as validator


@constexpr
def _shape_infer(x_shape, num_feature):
    """global batch normalization shape and axes infer"""
    if len(x_shape) == 4:
        axes = (0, 2, 3)
        re_shape = (1, num_feature, 1, 1)
    else:
        axes = (0,)
        re_shape = (1, num_feature)
    return axes, re_shape


class MaximumGrad(Composite):
    def __init__(self, grad_x=True, grad_y=True):
        super(MaximumGrad, self).__init__()
        self.grad_x = grad_x
        self.grad_y = grad_y
        self.select = P.Select()
        self.greater_equal = P.GreaterEqual()
        self.zeros_like = P.ZerosLike()
        self.sub = P.Sub()

    def construct(self, x, y, dout):
        cmp_result = self.greater_equal(x, y)
        dx = self.select(cmp_result, dout, self.zeros_like(dout))
        # dy = self.select(cmp_result, self.zeros_like(dout), dout)
        dy = dout - dx

        return dx, dy


class MinimumGrad(Composite):
    def __init__(self, grad_x=True, grad_y=True):
        super(MinimumGrad, self).__init__()
        self.grad_x = grad_x
        self.grad_y = grad_y
        self.select = P.Select()
        self.less_equal = P.LessEqual()
        self.zeros_like = P.ZerosLike()
        self.sub = P.Sub()

    def construct(self, x, y, dout):
        cmp_result = self.less_equal(x, y)
        dx = self.select(cmp_result, dout, self.zeros_like(dout))
        # dy = self.select(cmp_result, self.zeros_like(dout), dout)
        dy = dout - dx

        return dx, dy


class AbsGrad(Composite):
    def __init__(self):
        super(AbsGrad, self).__init__()
        self.mul = P.Mul()
        self.abs = P.Abs()
        self.add = P.TensorAdd()
        self.div = P.RealDiv()
        self.round = P.Round()

    def construct(self, input_x, dout):
        NUM_MAX = 32768
        mul_max = self.mul(input_x, P.Fill()(P.DType()(input_x), (1,), NUM_MAX))
        res_abs = self.abs(mul_max)
        res_div = self.div(mul_max, res_abs)
        res_round = self.round(res_div)
        res = self.mul(res_round, dout)
        return res


class BNTrainingUpdateX(Composite):
    def __init__(self, epsilon=1e-5, factor=0.1):
        super(BNTrainingUpdateX, self).__init__()
        self.epsilon = epsilon
        self.factor = factor
        self.mul = P.Mul()
        self.add = P.TensorAdd()
        self.add.add_prim_attr("output_precision", "float16")

    def construct(self, x, multiplier, addend):
        res_y = self.add(self.mul(multiplier, x), addend)
        return res_y


class BNTrainingUpdateSum(Composite):
    def __init__(self, epsilon=1e-5, factor=0.1):
        super(BNTrainingUpdateSum, self).__init__()
        self.epsilon = epsilon
        self.factor = factor
        self.mul = P.Mul()
        self.sub = P.Sub()
        self.add = P.TensorAdd()
        self.add_fp16 = P.TensorAdd()
        self.add_fp16.add_prim_attr("fix_precision", "float16")
        self.sqrt = P.Sqrt()
        self.reshape = P.Reshape()
        self.cast = P.Cast()
        self.dtype = P.DType()
        self.shape = P.Shape()

    def construct(self, x, sum_, square_sum, scale, offset, mean, variance):
        shape_x = self.shape(x)
        mid_shape = (1, shape_x[1], 1, 1)
        num = shape_x[0] * shape_x[2] * shape_x[3]
        num_rec = 1.0 / P.Fill()(self.dtype(x), (1,), num)
        save_mean_reduce = self.mul(sum_, num_rec)
        variance_div = self.mul(square_sum, num_rec)
        variance_square = self.mul(save_mean_reduce, save_mean_reduce)
        save_variance_reduce = self.sub(variance_div, variance_square)

        multiplier_add = self.add(save_variance_reduce, self.epsilon)
        multiplier_sqrt = self.sqrt(multiplier_add)
        multiplier_div = scale / multiplier_sqrt
        multiplier = self.reshape(multiplier_div, mid_shape)

        addend_mul = self.mul(multiplier_div, save_mean_reduce)
        addend_sub = self.sub(offset, addend_mul)
        addend = self.reshape(addend_sub, mid_shape)
        if num == 1:
            batch_var_scaler = 0.0
        else:
            batch_var_scaler = num / (num - 1)
        batch_var_scaler = P.Fill()(self.dtype(x), (1,), batch_var_scaler)
        batch_variance = save_variance_reduce * batch_var_scaler
        factor_reverse = 1.0 - self.factor
        mean_mul = save_mean_reduce * P.Fill()(self.dtype(x), (1,), self.factor)
        mean_mul_rev = mean * P.Fill()(self.dtype(x), (1,), factor_reverse)
        _mean = self.add(mean_mul, mean_mul_rev)

        var_mul = batch_variance * P.Fill()(self.dtype(x), (1,), self.factor)
        var_mul_rev = variance * P.Fill()(self.dtype(x), (1,), factor_reverse)
        _variance = self.add(var_mul, var_mul_rev)

        save_mean_reduce = P.InplaceAssign()(mean, _mean, save_mean_reduce)
        save_variance_reduce = P.InplaceAssign()(variance, _variance, save_variance_reduce)

        return multiplier, addend, save_mean_reduce, save_variance_reduce


class BNTrainingUpdate(Composite):
    def __init__(self, epsilon=1e-5, factor=0.1):
        super(BNTrainingUpdate, self).__init__()
        self.epsilon = epsilon
        self.factor = factor
        self.mul = P.Mul()
        self.sub = P.Sub()
        self.add = P.TensorAdd()
        self.add_fp16 = P.TensorAdd()
        self.add_fp16.add_prim_attr("fix_precision", "float16")
        self.sqrt = P.Sqrt()
        self.reshape = P.Reshape()
        self.cast = P.Cast()
        self.dtype = P.DType()
        self.shape = P.Shape()
        
    def construct(self, x, sum_, square_sum, scale, offset, mean, variance):
        shape_x = self.shape(x)
        mid_shape = (1, shape_x[1], 1, 1)
        num = shape_x[0] * shape_x[2] * shape_x[3]
        num_rec = 1.0 / P.Fill()(self.dtype(x), (1,), num)
        save_mean_reduce = self.mul(sum_, num_rec)
        variance_div = self.mul(square_sum, num_rec)
        variance_square = self.mul(save_mean_reduce, save_mean_reduce)
        save_variance_reduce = self.sub(variance_div, variance_square)

        multiplier_add = self.add(save_variance_reduce, self.epsilon)
        multiplier_sqrt = self.sqrt(multiplier_add)
        multiplier_div = scale / multiplier_sqrt
        multiplier = self.reshape(multiplier_div, mid_shape)

        addend_mul = self.mul(multiplier_div, save_mean_reduce)
        addend_sub = self.sub(offset, addend_mul)
        addend = self.reshape(addend_sub, mid_shape)
        res_y = self.add_fp16(self.mul(multiplier, x), addend)
        if num == 1:
            batch_var_scaler = 0.0
        else:
            batch_var_scaler = num / (num - 1)
        batch_var_scaler = P.Fill()(self.dtype(x), (1,), batch_var_scaler)
        batch_variance = save_variance_reduce * batch_var_scaler
        factor_reverse = 1.0 - self.factor
        mean_mul = save_mean_reduce * P.Fill()(self.dtype(x), (1,), self.factor)
        mean_mul_rev = mean * P.Fill()(self.dtype(x), (1,), factor_reverse)
        _mean = self.add(mean_mul, mean_mul_rev)

        var_mul = batch_variance * P.Fill()(self.dtype(x), (1,), self.factor)
        var_mul_rev = variance * P.Fill()(self.dtype(x), (1,), factor_reverse)
        _variance = self.add(var_mul, var_mul_rev)

        res_y = P.InplaceAssign()(mean, _mean, res_y)
        res_y = P.InplaceAssign()(variance, _variance, res_y)

        res = (res_y, save_mean_reduce, save_variance_reduce)
        return res


class BNTrainingUpdateGrad(Composite):
    def __init__(self, epsilon=0.0001):
        super(BNTrainingUpdateGrad, self).__init__()
        self.epsilon = epsilon
        self.cast = P.Cast()
        self.mul = P.Mul()
        self.mul.add_prim_attr("fix_precision", "float32")
        self.reshape = P.Reshape()
        self.sqrt = P.Sqrt()
        self.sqrt.add_prim_attr("fix_precision", "float32")
        self.dtype = P.DType()
        self.shape = P.Shape()
        self.reduce_sum_scale = P.ReduceSum()
        self.reduce_sum_scale.add_prim_attr("atomic_add", "scale_mul")
        self.reduce_sum_scale.add_prim_attr("fix_precision", "float32")
        self.reduce_sum_grad = P.ReduceSum()
        self.reduce_sum_grad.add_prim_attr("atomic_add", "grads")
        self.reduce_sum_grad.add_prim_attr("fix_precision", "float32")
        self.add = P.TensorAdd()
        self.add.add_prim_attr("fix_precision", "float32")
        self.div = P.RealDiv()
        self.div.add_prim_attr("fix_precision", "float32")

    def construct(self, grads, x, batch_mean, batch_variance):
        shape_x = self.shape(x)
        mid_shape = (1, shape_x[1], 1, 1)
        axis = [0, 2, 3]
        batch_mean_inverse = self.mul(batch_mean, -1)
        input_mean = self.reshape(batch_mean_inverse, mid_shape)
        x_sub = self.add(x, input_mean)

        data_adds = self.add(batch_variance, P.Fill()(self.dtype(x), (1,), self.epsilon))
        data_rsqrt = self.sqrt(data_adds)
        data_rsqrts = self.div(1.0, data_rsqrt)
        rsqrts_broadcast = self.reshape(data_rsqrts, mid_shape)
        x_norm = self.mul(x_sub, rsqrts_broadcast)

        scale_mul = self.mul(grads, x_norm)
        return (self.reduce_sum_scale(scale_mul, axis), self.reduce_sum_grad(grads, axis))


class BNTrainingReduceGrad(Composite):
    def __init__(self, epsilon=0.0001):
        super(BNTrainingReduceGrad, self).__init__()
        self.sqrt = P.Sqrt()
        self.epsilon = epsilon
        self.mul = P.Mul()
        self.mul_fp16_out = P.Mul()
        self.mul_fp16_out.add_prim_attr("output_precision", "float16")
        self.div = P.RealDiv()
        self.reshape = P.Reshape()
        self.add = P.TensorAdd()
        self.reshape = P.Reshape()

    def construct(self, grads, x, diff_scale, diff_offset, scale, saved_mean, saved_variance):
        shape_grads = P.Shape()(grads)
        num = shape_grads[0] * shape_grads[2] * shape_grads[3]
        num_rec = 1.0 / P.Fill()(P.DType()(grads), (1,), num)
        mid_shape = (1, shape_grads[1], 1, 1)

        data_sqrt = self.sqrt(self.add(saved_variance, self.epsilon))
        scale_inv = self.mul(diff_scale, num_rec)
        scale_inv_reverse = self.mul(diff_scale, (-1.0) * num_rec)
        offset_inv_reverse = self.mul(diff_offset, (-1.0) * num_rec)

        multiplier = self.div(scale_inv_reverse, data_sqrt)
        addend_div = self.div(saved_mean, data_sqrt)
        addend_mul = self.mul(addend_div, scale_inv)
        addend = self.add(addend_mul, offset_inv_reverse)

        multiplier_reshape = self.reshape(multiplier, mid_shape)
        addend_reshape = self.reshape(addend, mid_shape)
        coef_mul = self.mul(multiplier_reshape, x)
        coef_add = self.add(grads, coef_mul)
        coef = self.add(coef_add, addend_reshape)

        mul_scale = self.div(scale, data_sqrt)
        mul_scale_reshape = self.reshape(mul_scale, mid_shape)
        res = self.mul_fp16_out(coef, mul_scale_reshape)
        return res


class ApplyMomentum(Composite):
    def __init__(self,
                 use_nesterov=False,
                 use_locking=False,
                 gradient_scale=1.0):
        super(ApplyMomentum, self).__init__()
        self.gradient_scale = validator.check_type('gradient_scale', gradient_scale, [float])
        self.fake_output_assign_1 = P.InplaceAssign()
        self.fake_output_assign_1.add_prim_attr("fake_output", True)
        self.fake_output_assign_2 = P.InplaceAssign()
        self.fake_output_assign_2.add_prim_attr("fake_output", True)

    def construct(self, variable, accumulation, learning_rate, gradient, momentum):
        gradient = gradient * self.gradient_scale
        momt_accumulation = accumulation * momentum
        accumulation_inplace = momt_accumulation + gradient

        # if not self.use_nesterov:
        sum_gradient = accumulation_inplace * learning_rate
        variable_inplace = variable - sum_gradient
        # else:
        #     variable_inplace = variable - gradient * learning_rate - \
        #         accumulation_inplace * momentum * learning_rate

        accumulation_inplace = self.fake_output_assign_1(accumulation, accumulation_inplace, accumulation_inplace)
        variable_inplace = self.fake_output_assign_2(variable, variable_inplace, variable_inplace)
        return accumulation_inplace, variable_inplace


class BiasAdd(Composite):
    def __init__(self):
        super(BiasAdd, self).__init__()

    def construct(self, x, bias):
        shape = P.Shape()(x)
        if len(shape) == 4:
            bias_shape = (1, P.Shape()(bias)[0], 1, 1)  # NCHW
        else:
            bias_shape = (1, P.Shape()(bias)[0])
        res = x + P.Reshape()(bias, bias_shape)
        return res

class BiasAddGrad(Composite):
    def __init__(self):
        super(BiasAddGrad, self).__init__()

    def construct(self, x):
        shape_x = P.Shape()(x)
        reduce_axis = [0]
        for i in range(2, len(shape_x)):
            reduce_axis.append(i)

        res = P.ReduceSum()(x, reduce_axis)
        return res


class EqualCount(Composite):
    def __init__(self):
        super(EqualCount, self).__init__()

    def construct(self, x, y):
        equal_bool = P.Equal()(P.Cast()(x, DT.float32), P.Cast()(y, DT.float32))
        equal_count = P.Cast()(equal_bool, DT.float16)

        axes = (0,)
        res = P.ReduceSum()(equal_count, axes)
        res = P.Cast()(res, P.DType()(x))
        return res

# Black BNTrainingReduce + White BNTrainingReduceGrad + White BNTrainingUpdate + White BNTrainingUpdateGrad


class FusedBatchNorm_4(Cell):
    def __init__(self):
        super(FusedBatchNorm_4, self).__init__()
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode=1)
        self.bn_training_reduce_grad = BNTrainingReduceGrad()
        self.bn_training_update = BNTrainingUpdate()

    def construct(self, x, scale, b, mean, variance):
        sum_, square_sum_ = self.bn_training_reduce(x)
        ret = self.bn_training_update(x, sum_, square_sum_, scale, b, mean, variance)
        return ret

    def bprop(self, x, scale, b, mean, variance, out, dout):
        saved_mean = out[1]
        saved_variance = out[2]
        diff_scale, diff_offset = BNTrainingUpdateGrad()(dout[0], x, saved_mean, saved_variance)
        y = self.bn_training_reduce_grad(dout[0], x, diff_scale, diff_offset, scale, saved_mean, saved_variance)
        return y, diff_scale, diff_offset, zeros_like(mean), zeros_like(variance)

# Black BNTrainingReduce + Black BNTrainingReduceGrad + White BNTrainingUpdate + White BNTrainingUpdateGrad


class FusedBatchNorm(Cell):
    def __init__(self, mode=0, epsilon=1e-5, momentum=0.1):
        super(FusedBatchNorm, self).__init__()
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode=1)
        self.bn_training_update_sum = BNTrainingUpdateSum()
        self.bn_training_update_x = BNTrainingUpdateX()

    def construct(self, x, scale, b, mean, variance):
        sum_, square_sum_ = self.bn_training_reduce(x)
        multiplier, addend, save_mean_reduce, save_variance_reduce = \
            self.bn_training_update_sum(x, sum_, square_sum_, scale, b, mean, variance)
        ret = self.bn_training_update_x(x, multiplier, addend)
        return ret, save_mean_reduce, save_variance_reduce

    def bprop(self, x, scale, b, mean, variance, out, dout):
        saved_mean = out[1]
        saved_variance = out[2]
        diff_scale, diff_offset = BNTrainingUpdateGrad()(dout[0], x, saved_mean, saved_variance)
        y = G.BNTrainingReduceGrad()(dout[0], x, diff_scale, diff_offset, scale, saved_mean, saved_variance)
        return y, diff_scale, diff_offset, zeros_like(mean), zeros_like(variance)

# Unused, backup version


class FusedBatchNorm_2(Cell):
    def __init__(self):
        super(FusedBatchNorm_2, self).__init__()
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode=1)
        self.bn_training_update = BNTrainingUpdate()

    def construct(self, x, scale, b, mean, variance):
        sum_, square_sum_ = self.bn_training_reduce(x)
        ret = self.bn_training_update(x, sum_, square_sum_, scale, b, mean, variance)
        return ret

    def bprop(self, x, scale, b, mean, variance, out, dout):
        saved_mean = out[1]
        saved_variance = out[2]
        diff_scale, diff_offset = BNTrainingUpdateGrad()(dout[0], x, saved_mean, saved_variance)
        y = G.BNTrainingReduceGrad()(dout[0], x, diff_scale, diff_offset, scale, saved_mean, saved_variance)
        return y, diff_scale, diff_offset, zeros_like(mean), zeros_like(variance)


class ReduceMean(Composite):
    """operator ReduceMean
    Parameters:
    -----------
    x: Tensor
        input tensor.
    axis: Tuple
        the axis of reduce
    keep_dimps: bool
        if true, retains reduced dimentions with length 1.

    Returns
    -------
    res: Tensor
        output tensor, has the same shape and type as the input tensor.
    """

    def __init__(self, keep_dims=True):
        super(ReduceMean, self).__init__()
        self.keep_dims = validator.check_type('keep_dims', keep_dims, [bool])
        self.sum = P.ReduceSum(self.keep_dims)

    def construct(self, x, axis):
        shape = P.Shape()(x)
        value_num = 1
        for i in axis:
            value_num *= shape[i]

        data_sum = self.sum(x, axis)
        avg = 1.0 / P.Fill()(P.DType()(x), (1,), value_num)
        res = data_sum * avg
        return res


class ReLU(Composite):
    def __init__(self):
        super(ReLU, self).__init__()
        self.max = P.Maximum()

    def construct(self, x):
        return self.max(P.Fill()(P.DType()(x), P.Shape()(x), 0.0), x)


class SoftmaxCrossEntropyWithLogits(Composite):
    """Computes softmax cross entropy cost.
    softmax = e^(x-max) / Σ(e^x-max))
    log(softmax) = (x-max) - log(Σe^(x-max))
    cross_entropy = -Σ(y * log(softmax)))

    Parameters
    ----------
    features: Tensor
        input tensor contains shape and dtype attributes.
        source data type support "float16", "float32".
    labels: Tensor
        input tensor contains shape and dtype attributes.
        must have the same type as 'features'.

    Returns
    -------
    loss: Tensor
        data of output.
        has the same type as 'features'
    backprop: Tensor
        data of output.
        has the same type as 'features'
    """

    def __init__(self):
        super(SoftmaxCrossEntropyWithLogits, self).__init__()
        self.max = P.ReduceMax(keep_dims=True)
        self.sum_keep_dims = P.ReduceSum(keep_dims=True)

    def construct(self, features, labels):
        data_max = self.max(features, (1,))
        data_sub = features - data_max
        data_exp = P.Exp()(data_sub)
        data_sum = self.sum_keep_dims(data_exp, (1,))
        data_div = data_exp / data_sum
        data_log_tmp = P.Log()(data_sum)
        data_log = data_sub - data_log_tmp
        data_mul = labels * data_log
        data_muls = P.Neg()(data_mul)
        loss = P.ReduceSum()(data_muls, (1,))
        backprop = data_div - labels
        return loss, backprop

    def bprop(self, features, labels, out, dout):
        grad = out[1]
        grad = grad * P.ExpandDims()(dout[0], -1)
        return grad, P.ZerosLike()(labels)


class LayerNormForward(Composite):
    """ Forward function of the LayerNorm operator. """
    def __init__(self, begin_norm_axis=1, begin_params_axis=1):
        super(LayerNormForward, self).__init__()
        self.begin_norm_axis = validator.check_type('begin_norm_axis', begin_norm_axis, [int])
        self.begin_params_axis = validator.check_type('begin_params_axis', begin_params_axis, [int])
        self.mul = P.Mul()
        self.sum_keep_dims = P.ReduceSum(keep_dims=True)
        self.sub = P.Sub()
        self.add = P.TensorAdd()
        self.log = P.Log()
        self.exp = P.Exp()
        self.eps = P.Eps()

    def construct(self, input_x, input_gamma, input_beta):
        shape_x = P.Shape()(input_x)

        # Calculate the scaling ratio of the average
        begin_norm_axis = self.begin_norm_axis
        if begin_norm_axis < 0:
            begin_norm_axis += len(shape_x)
        reduce_axis = ()
        for i in range(len(shape_x)):
            if i > begin_norm_axis or i == begin_norm_axis:
                reduce_axis = reduce_axis + (i,)

        reduce_elts = 1.0
        for i in reduce_axis:
            reduce_elts *= shape_x[i]
        mean_cof = 1.0 / reduce_elts

        # Calculate mean
        mean_muls = self.mul(input_x, mean_cof)
        mean = self.sum_keep_dims(mean_muls, reduce_axis)

        # Calculate variance
        variance_sub = self.sub(input_x, mean)
        variance_mul = self.mul(variance_sub, variance_sub)
        variance_muls = self.mul(variance_mul, mean_cof)
        variance = self.sum_keep_dims(variance_muls, reduce_axis)

        # Calculate normalize
        normalize_sub = self.sub(input_x, mean)
        epsilon = self.eps(input_x)
        normalize_add = self.add(variance, epsilon)
        normalize_log = self.log(normalize_add)
        normalize_log_mul = self.mul(normalize_log, -0.5)
        normalize_exp = self.exp(normalize_log_mul)
        normalize_mul = self.mul(normalize_sub, normalize_exp)

        # Calculate scale and translate
        if self.begin_params_axis == 0:
            scale_mul = self.mul(input_gamma, normalize_mul)
            res = self.add(scale_mul, input_beta)
        else:
            scale_mul = self.mul(input_gamma, normalize_mul)
            res = self.add(scale_mul, input_beta)

        return res, mean, variance


class LayerNormXBackprop(Composite):
    def __init__(self):
        super(LayerNormXBackprop, self).__init__()
        self.sum_keep_dims = P.ReduceSum(keep_dims=True)
        self.log = P.Log()
        self.exp = P.Exp()
        self.eps = P.Eps()

    def construct(self, dy, input_x, variance, mean, input_gamma):
        shape_x = P.Shape()(input_x)
        shape_mean = P.Shape()(mean)
        reduce_axis = ()
        flag = -1
        min_l = 0
        if len(shape_x) > len(shape_mean):
            min_l = len(shape_x)
        else:
            min_l = len(shape_mean)
        for i in range(min_l):
            if (shape_x[i] != shape_mean[i]) and (flag == -1):
                flag = i
        if flag != -1:
            for i in range(flag, len(shape_x)):
                reduce_axis = reduce_axis + (i,)
        else:
            reduce_axis = reduce_axis + (len(shape_x) - 1,)
        mean_num = 1.0
        for i in reduce_axis:
            mean_num *= shape_x[i]
        pd_xl = input_gamma * dy
        epsilon = self.eps(input_x)
        var_elta = variance + epsilon
        var_elta_log = self.log(var_elta)
        var_elta_mul = var_elta_log * -0.5
        var_elta_2 = P.Exp()(var_elta_mul)
        pdvar1_mul = var_elta_2 * var_elta_2
        pd_var_1 = pdvar1_mul * var_elta_2
        sub_x_mean = input_x - mean
        pdvar_mul1 = pd_xl * sub_x_mean
        pdvar_sum = self.sum_keep_dims(pdvar_mul1, reduce_axis)
        pdvar_mul3 = pdvar_sum * pd_var_1
        pd_var = pdvar_mul3 * -0.5
        pdmean1_sum = self.sum_keep_dims(pd_xl, reduce_axis)
        pdmean1_mul = pdmean1_sum * var_elta_2
        pd_mean_1 = pdmean1_mul * -1.0
        pdmean2_mul1 = sub_x_mean * -2.0
        pdmean2_sum = self.sum_keep_dims(pdmean2_mul1, reduce_axis)
        pdmean2_mul3 = pdmean2_sum * (1.0 / mean_num)
        pd_mean_2 = pd_var * pdmean2_mul3
        pd_mean = pd_mean_2 + pd_mean_1
        pd_x_1 = var_elta_2 * pd_xl
        pdx2_mul = pd_var * sub_x_mean
        pd_x_2 = pdx2_mul * (2.0 * (1.0 / mean_num))
        pd_x_3 = pd_mean * (1.0 / mean_num)
        pdx_add = pd_x_1 + pd_x_2
        pd_x = pdx_add + pd_x_3
        return pd_x


class LayerNormBetaGammaBackprop(Composite):
    def __init__(self):
        super(LayerNormBetaGammaBackprop, self).__init__()
        self.sum_not_keep_dims = P.ReduceSum(keep_dims=False)
        self.log = P.Log()
        self.exp = P.Exp()
        self.eps = P.Eps()

    def construct(self, dy, input_x, variance, mean, shape_gamma):
        shape_x = P.Shape()(input_x)
        params_axis = ()

        if len(shape_x) != len(shape_gamma):
            sub = len(shape_x) - len(shape_gamma)
            for i in range(sub):
                params_axis = params_axis + (i,)

        pd_beta = self.sum_not_keep_dims(dy, params_axis)
        epsilon = self.eps(input_x)
        var_elta = variance + epsilon
        var_elta_log = self.log(var_elta)
        var_elta_mul = var_elta_log * -0.5
        var_elta_2 = P.Exp()(var_elta_mul)
        sub_x_mean = input_x - mean
        var_elta_2_cast = var_elta_2
        xl_mul = var_elta_2_cast * sub_x_mean
        pdga_mul = dy * xl_mul
        pd_gamma = self.sum_not_keep_dims(pdga_mul, params_axis)
        return pd_beta, pd_gamma


class LogSoftmax(Composite):
    """return the result of log(Softmax(input_x))

    Parameters
    ----------
    input_x: Tensor
        input data
    axis: int
        axis along which LogSoftmax will be computed.

    Return
    ------
        res: Tensor
    """

    def __init__(self, axis=-1):
        super(LogSoftmax, self).__init__()
        self.axis = validator.check_type('axis', axis, [int])
        self.max_keep_dims = P.ReduceMax(keep_dims=True)
        self.sub = P.Sub()
        self.exp = P.Exp()
        self.sum_keep_dims = P.ReduceSum(keep_dims=True)
        self.log = P.Log()
        self.mul = P.Mul()

    def construct(self, input_x):
        data_max = self.max_keep_dims(input_x, (self.axis,))
        data_sub = self.sub(input_x, data_max)

        data_exp = self.exp(data_sub)
        data_sum = self.sum_keep_dims(data_exp, (self.axis,))
        data_log = self.log(data_sum)

        res = self.sub(data_sub, data_log)
        return res

    def bprop(self, input_x, out, dout):
        input_x = out
        input_dy = dout

        data_exp = self.exp(input_x)
        data_sum = self.sum_keep_dims(input_dy, (self.axis,))
        data_softmax = self.mul(data_exp, data_sum)

        res = self.sub(input_dy, data_softmax)
        return (res,)


class Tanh(Composite):
    def __init__(self):
        super(Tanh, self).__init__()
        self.abs = P.Abs()
        self.add = P.TensorAdd()
        self.div = P.RealDiv()
        self.mul = P.Mul()
        self.mul_fp16 = P.Mul()
        self.mul_fp16.add_prim_attr("output_precision", "float16")
        self.exp = P.Exp()

    def construct(self, input_x):
        input_abs = self.abs(input_x)
        sign_flag = self.div(input_x, input_abs)
        sign_flag_neg = self.mul(sign_flag, -1.0)

        power_val = self.mul(input_abs, -2.0)
        exp_val = self.exp(power_val)
        up_val = self.add(exp_val, -1.0)
        down_val = self.add(exp_val, 1.0)

        div_val = self.div(up_val, down_val)
        res = self.mul(sign_flag_neg, div_val)
        return res

    def bprop(self, input_x, out, dout):
        input_y = out
        input_dy = dout

        data_square = self.mul(input_y, input_y)
        data_mul = self.mul(data_square, -1.0)
        anuminate = self.add(data_mul, 1.0)
        res = self.mul_fp16(anuminate, input_dy)

        return (res,)


class Gelu(Composite):
    def __init__(self):
        super(Gelu, self).__init__()
        self.add = P.TensorAdd()
        self.abs = P.Abs()
        self.exp = P.Exp()
        self.neg = P.Neg()
        self.minimum = P.Minimum()
        self.div = P.RealDiv()
        self.mul = P.Mul()
        self.CSVALUE = 0.044715
        self.CSVALUE_A = 1.59576912
        self.CSVALUE_5 = 0.3989422804
        self.CSVALUE_3B = 0.2140644488

    def construct(self, input_x):
        def _tanh_parameter_compute(data_x):
            """
            compute the parameter of tanh:
            return: result equal (x+0.044715*tf.pow(x,3))
            """
            mul_0 = self.mul(data_x, data_x)
            pow_0 = self.mul(mul_0, data_x)
            mul_1 = self.mul(pow_0, self.CSVALUE)
            result = self.add(data_x, mul_1)

            return result

        tanh_parameter = _tanh_parameter_compute(input_x)
        mul_0 = self.mul(tanh_parameter, 1.5957691)

        mul_0_min = self.minimum(mul_0, 0.0)
        right_mul = self.exp(mul_0_min)

        mul_0_abs = self.abs(mul_0)
        mul_0_abs_neg = self.mul(mul_0_abs, -1.0)
        mul_0_abs_neg_exp = self.exp(mul_0_abs_neg)

        mul_0_abs_neg_exp_add = self.add(mul_0_abs_neg_exp, 1.0)
        left_mul = self.div(input_x, mul_0_abs_neg_exp_add)

        result = self.mul(left_mul, right_mul)
        return result

    def bprop(self, input_x, out, dout):
        data_x = input_x
        data_gelu = out
        data_dy = dout

        def _math_four_compute(data_x):
            """
            return: math_four equal 2*(np(sqrt(2 / np.pi)*(x + 0.044715*tf.pow(x, 3)))
            """
            datax_pow = data_x * data_x * data_x
            datax_muls_c = self.mul(datax_pow, self.CSVALUE)
            datax_addx = self.add(datax_muls_c, data_x)
            datax_muls_s = self.mul(datax_addx, self.CSVALUE_A)

            return datax_muls_s

        # common part
        math_four = _math_four_compute(data_x)
        math_four_abs = self.abs(math_four)
        math_four_abs_neg = self.mul(math_four_abs, -1.0)
        math_four_abs_neg_exp = self.exp(math_four_abs_neg)
        math_four_min = self.minimum(math_four, 0.0)

        # dividend part
        datax_pow = self.mul(data_x, data_x)
        datax_pow_mul = self.mul(datax_pow, self.CSVALUE_3B)
        datax_pow_mul_add = self.add(datax_pow_mul, self.CSVALUE_A)
        data_gelu_mul = self.mul(data_gelu, datax_pow_mul_add)
        math_four_min_2 = self.mul(math_four_min, 2.0)
        div_right = self.mul(data_gelu_mul, math_four_abs_neg_exp)
        div_left = self.exp(math_four_min_2)
        dividend = self.add(div_left, div_right)

        # divisor part
        div_0 = self.add(math_four_abs_neg_exp, 1.0)
        div_1 = self.exp(math_four_min)
        divisor = self.mul(div_1, div_0)
        res_grad = self.div(dividend, divisor)

        result = self.mul(res_grad, data_dy)
        return (result,)


class Softmax(Composite):
    def __init__(self, axis):
        super(Softmax, self).__init__()
        validator.check_type("axis", axis, [int, tuple])
        if isinstance(axis, int):
            self.axis = (axis,)
        else:
            self.axis = axis
        for item in self.axis:
            validator.check_type("item of axis", item, [int])
        self.max = P.ReduceMax(keep_dims=True)
        self.sub = P.Sub()
        self.exp = P.Exp()
        self.sum = P.ReduceSum(keep_dims=True)
        self.mul = P.Mul()

    def construct(self, x):
        max_x = self.max(x, self.axis)
        data_sub = self.sub(x, max_x)
        data_exp = self.exp(data_sub)
        data_expsum = self.sum(data_exp, self.axis)
        output = data_exp / data_expsum
        return output

    def bprop(self, x, out, dout):
        mul_res = self.mul(dout, out)
        sum_res = self.sum(mul_res, self.axis)
        sub_res = self.sub(dout, sum_res)
        res = self.mul(sub_res, out)
        return (res,)

class BatchNorm2d(Cell):
    """Batch Normalization base class."""
    @cell_attr_register
    def __init__(self,
                 num_features,
                 eps=1e-5,
                 momentum=0.9,
                 affine=True,
                 gamma_init='ones',
                 beta_init='zeros',
                 moving_mean_init='zeros',
                 moving_var_init='ones',
                 use_batch_statistics=True,
                 device_num_each_group=1):
        super(BatchNorm2d, self).__init__()
        if num_features < 1:
            raise ValueError("num_features must be at least 1")

        if momentum < 0 or momentum > 1:
            raise ValueError("momentum should be a number in range [0, 1], but got {}".format(momentum))

        self.use_batch_statistics = use_batch_statistics
        self.num_features = num_features
        self.eps = eps
        self.moving_mean = Parameter(initializer(
            moving_mean_init, num_features), name="mean", requires_grad=False)
        self.moving_variance = Parameter(initializer(
            moving_var_init, num_features), name="variance", requires_grad=False)
        self.gamma = Parameter(initializer(
            gamma_init, num_features), name="gamma", requires_grad=affine)
        self.beta = Parameter(initializer(
            beta_init, num_features), name="beta", requires_grad=affine)
        self.group = check_int_positive(device_num_each_group)
        self.is_global = False
        if self.group != 1:
            self.rank_id = get_rank()
            self.rank_size = get_group_size()
            self.device_list = [i for i in range(0, self.rank_size)]
            self.rank_list = self.list_group(self.device_list, self.group)
            self.rank_list_idx = len(self.rank_list)
            for i in range(self.rank_list_idx):
                if self.rank_id in self.rank_list[i] and self.group != 1:
                    self.is_global = True
                    management.create_group('group' + str(i), self.rank_list[i])
                    self.all_reduce = P.AllReduce(P.ReduceOp.SUM, 'group' + str(i)).add_prim_attr('fusion', 1)
        self.shape = P.Shape()
        self.reduce_mean = P.ReduceMean(keep_dims=True)
        self.square = P.Square()
        self.sqrt = P.Sqrt()
        self.cast = P.Cast()
        self.dtype = P.DType()
        self.reshape = P.Reshape()
        self.is_ascend = context.get_context("device_target") == "Ascend"
        self.is_graph_mode = context.get_context("mode") == context.GRAPH_MODE

        if context.get_context("enable_ge"):
            self.is_ge_backend = True
            self.momentum = Tensor(1.0 - momentum, DT.float32)
        else:
            self.is_ge_backend = False
            self.momentum = 1.0 - momentum
        if self.is_graph_mode and self.is_ge_backend:
            self.bn_train = P.BatchNorm(is_training=True,
                                        epsilon=self.eps)
        else:
            self.bn_train = FusedBatchNorm(mode=1,
                                           epsilon=self.eps,
                                           momentum=self.momentum)
        self.bn_infer = P.BatchNorm(is_training=False, epsilon=self.eps)

        data_parallel_strategy = ((1,), (1,))
        data_parallel_strategy_one = ((1,), ())
        self.sub_mean = P.Sub().set_strategy(data_parallel_strategy)
        self.sub_var = P.Sub().set_strategy(data_parallel_strategy)
        self.mul_mean = P.Mul().set_strategy(data_parallel_strategy_one)
        self.mul_var = P.Mul().set_strategy(data_parallel_strategy_one)
        self.assign_sub_mean = P.AssignSub().set_strategy(data_parallel_strategy)
        self.assign_sub_var = P.AssignSub().set_strategy(data_parallel_strategy)

    def _check_data_dim(self, x):
        raise NotImplementedError

    def list_group(self, world_rank, group_size):
        if group_size > get_group_size():
            raise ValueError("group size can not be greater than local rank size, group size is {}, "
                             "local_rank_size is {}".format(group_size, get_group_size()))
        if len(world_rank) % group_size != 0:
            raise ValueError("please make your group size correct.")
        world_rank_list = zip(*(iter(world_rank),) * group_size)
        group_list = [list(i) for i in world_rank_list]
        return group_list

    def _global_sync(self, x, axes, re_shape):
        """calculate global batch normalization output"""
        x_mean = self.reduce_mean(x, axes)
        x_mean_square = self.reduce_mean(self.square(x), axes)
        global_batch_mean = self.all_reduce(x_mean) / self.group
        global_batch_mean_square = self.all_reduce(x_mean_square) / self.group
        global_mean = global_batch_mean
        global_var = global_batch_mean_square - self.square(global_mean)
        var_sqrt = self.sqrt(global_var + self.eps)
        mean_first = (x - global_mean) / var_sqrt
        y = mean_first * self.reshape(self.gamma, re_shape) + self.reshape(self.beta, re_shape)

        mean_sub = self.sub_mean(self.reshape(self.moving_mean, re_shape), global_mean)
        tmp_mean = self.mul_mean(mean_sub, self.cast(self.momentum, self.dtype(mean_sub)))
        mean_sub2 = self.sub_var(self.reshape(self.moving_mean, re_shape), global_var)
        tmp_variance = self.mul_var(mean_sub2, self.cast(self.momentum, self.dtype(mean_sub2)))
        y = F.depend(y, self.assign_sub_mean(self.moving_mean, self.reshape(tmp_mean, self.shape(self.moving_mean))))
        y = F.depend(y, self.assign_sub_var(self.moving_variance,
                                            self.reshape(tmp_variance, self.shape(self.moving_variance))))
        return y

    def construct(self, x):
        if self.training and self.use_batch_statistics:
            y = self.bn_train(x,
                              self.gamma,
                              self.beta,
                              self.moving_mean,
                              self.moving_variance)[0]
        else:
            y = self.bn_infer(x,
                              self.gamma,
                              self.beta,
                              self.moving_mean,
                              self.moving_variance)[0]
        return y

    def extend_repr(self):
        return 'num_features={}, eps={}, momentum={}, gamma={}, beta={}, moving_mean={}, moving_variance={}'.format(
            self.num_features, self.eps, self.momentum, self.gamma, self.beta, self.moving_mean, self.moving_variance)

class LayerNorm(Cell):
    r"""
    Applies Layer Normalization over a mini-batch of inputs.

    Layer normalization is widely used in recurrent neural networks. It applies
    normalization over a mini-batch of inputs for each single training case as described
    in the paper `Layer Normalization <https://arxiv.org/pdf/1607.06450.pdf>`_. Unlike batch
    normalization, layer normalization performs exactly the same computation at training and
    testing times. It can be described using the following formula. It is applied across all channels
    and pixel but only one batch size.

    .. math::
        y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta

    Args:
        normalized_shape (Union(tuple[int], list[int]): The normalization is performed over axis
            `begin_norm_axis ... R - 1`.
        begin_norm_axis (int): It first normalization dimension: normalization will be performed along dimensions
            `begin_norm_axis: rank(inputs)`, the value should be in [-1, rank(input)). Default: -1.
        begin_params_axis (int): The first parameter(beta, gamma)dimension: scale and centering parameters
            will have dimensions `begin_params_axis: rank(inputs)` and will be broadcast with
            the normalized inputs accordingly, the value should be in [-1, rank(input)). Default: -1.
        gamma_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the gamma weight.
            The values of str refer to the function `initializer` including 'zeros', 'ones', 'xavier_uniform',
            'he_uniform', etc. Default: 'ones'.
        beta_init (Union[Tensor, str, Initializer, numbers.Number]): Initializer for the beta weight.
            The values of str refer to the function `initializer` including 'zeros', 'ones', 'xavier_uniform',
            'he_uniform', etc. Default: 'zeros'.

    Inputs:
        - **input_x** (Tensor) - The shape of 'input_x' is :math:`(x_1, x_2, ..., x_R)`,
          and `input_shape[begin_norm_axis:]` is equal to `normalized_shape`.

    Outputs:
        Tensor, the normalized and scaled offset tensor, has the same shape and data type as the `input_x`.

    Examples:
        >>> x = Tensor(np.ones([20, 5, 10, 10]), mindspore.float32)
        >>> shape1 = x.shape()[1:]
        >>> m = nn.LayerNorm(shape1,  begin_norm_axis=1, begin_params_axis=1)
        >>> m(x)
    """

    def __init__(self,
                 begin_norm_axis=-1,
                 begin_params_axis=-1
                 ):
        super(LayerNorm, self).__init__()
        self.begin_norm_axis = begin_norm_axis
        self.begin_params_axis = begin_params_axis
        self.layer_norm = LayerNormForward(begin_norm_axis, begin_params_axis)
        self.layer_norm_x_grad = LayerNormXBackprop()
        self.layer_norm_beta_gamma = LayerNormBetaGammaBackprop()
        self.layer_norm_grad = G.LayerNormGrad(self.begin_norm_axis, self.begin_params_axis)

    def construct(self, input_x, input_gamma, input_beta):
        return self.layer_norm(input_x, input_gamma, input_beta)

    # case 1
    def bprop(self, input_x, input_gamma, input_beta, out, dout):
        dx, d_gamma, d_beta = self.layer_norm_grad(input_x, dout[0], out[2], dout[1], input_gamma)
        return dx, d_gamma, d_beta

    # case 3
    # def bprop(self, input_x, input_gamma, input_beta, out, dout):
    #     mean = out[1]
    #     variance = out[2]
    #     dy = dout[0]
    #     pd_x = self.layer_norm_x_grad(dy, input_x, variance, mean, input_gamma)
    #     shape_gamma = P.Shape()(input_gamma)
    #     pd_beta, pd_gamma = self.layer_norm_beta_gamma(dy, input_x, variance, mean, shape_gamma)
    #     return pd_x, pd_gamma, pd_beta

class LambUpdateWithLR(Composite):
    def __init__(self):
        super(LambUpdateWithLR, self).__init__()
        self.greater = P.Greater()
        self.select = P.Select()
        self.div = P.RealDiv()
        self.min = P.Minimum()
        self.max = P.Maximum()
        self.mul = P.Mul()
        self.sub = P.Sub()
        self.fake_output_assign = P.InplaceAssign()
        self.fake_output_assign.add_prim_attr("fake_output", True)

    def construct(self, input0, input1, input2, input3, input4, input5, greater_y, select_e, minimum_y):
        greater0 = self.greater(input0, greater_y)
        greater1 = self.greater(input1, greater_y)
        real_div0 = self.div(input1, input2)
        select0 = self.select(greater0, real_div0, select_e)
        select1 = self.select(greater1, select0, select_e)
        min0 = self.min(select1, minimum_y)
        max0 = self.max(min0, greater_y)
        mul0 = self.mul(max0, input3)
        mul1 = self.mul(mul0, input4)
        sub0 = self.sub(input5, mul1)
        sub0 = self.fake_output_assign(input5, sub0, sub0)
        return sub0

class LambNextMV(Composite):
    def __init__(self):
        super(LambNextMV, self).__init__()
        self.mul = P.Mul()
        self.add = P.TensorAdd()
        self.div = P.RealDiv()
        self.sqrt = P.Sqrt()
        self.rsqrt = P.Rsqrt()
        self.fake_output_assign_1 = P.InplaceAssign()
        self.fake_output_assign_1.add_prim_attr("fake_output", False)
        self.fake_output_assign_2 = P.InplaceAssign()
        self.fake_output_assign_2.add_prim_attr("fake_output", False)


    def construct(self, input1, input2, input3, input4, input5, input6, input7,
                  input8, input9, inputx0, inputx1, inputx2, inputx3):
        mul3 = self.mul(inputx1, input1)
        mul2 = self.mul(inputx0, input2)
        add1 = self.add(mul2, mul3)
        realdiv1 = self.div(add1, input3)
        add2 = self.add(realdiv1, inputx3)
        sqrt0 = self.rsqrt(add2)
        sqrt1 = self.sqrt(realdiv1)
        add4 = self.add(sqrt1, inputx3)
        mul1 = self.mul(input9, input4)
        mul0 = self.mul(input8, input5)
        add0 = self.add(mul0, mul1)
        realdiv0 = self.div(add0, input6)
        realdiv2 = self.mul(realdiv0, sqrt0)
        realdiv4 = self.div(realdiv0, add4)
        mul4 = self.mul(inputx2, input7)
        add3 = self.add(realdiv2, mul4)

        add3 = self.fake_output_assign_1(input5, add0, add3)
        add3 = self.fake_output_assign_2(input2, add1, add3)

        return add3, realdiv4
