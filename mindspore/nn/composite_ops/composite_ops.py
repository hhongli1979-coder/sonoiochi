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
from typing import Iterable
import mindspore.common.dtype as DT
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops import composite as C
from ..cell import Cell, Composite
from ..._checkparam import ParamValidator as validator
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
from mindspore.nn.optim.optimizer import Optimizer
from mindspore.common.initializer import initializer
from mindspore.ops.composite.multitype_ops.zeros_like_impl import zeros_like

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
        dy = self.select(cmp_result, self.zeros_like(dout), dout)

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
        dy = self.select(cmp_result, self.zeros_like(dout), dout)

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
        mul_max = self.mul(input_x, P.Fill()(P.DType()(input_x), (1, ), NUM_MAX))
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

    def construct(self, x, sum, square_sum, scale, offset, mean, variance):
        shape_x = self.shape(x)
        mid_shape = (1, shape_x[1], 1, 1)
        num = shape_x[0] * shape_x[2] * shape_x[3]
        num_rec = 1.0 / P.Fill()(self.dtype(x), (1,), num)
        save_mean_reduce = self.mul(sum, num_rec)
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
    
    def construct(self, x, sum, square_sum, scale, offset, mean, variance):
        shape_x = self.shape(x)
        mid_shape = (1, shape_x[1], 1, 1)
        num = shape_x[0] * shape_x[2] * shape_x[3]
        num_rec = 1.0 / P.Fill()(self.dtype(x), (1, ), num) 
        save_mean_reduce = self.mul(sum, num_rec)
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
        batch_var_scaler = P.Fill()(self.dtype(x), (1, ), batch_var_scaler)
        batch_variance = save_variance_reduce * batch_var_scaler
        factor_reverse = 1.0 - self.factor
        mean_mul = save_mean_reduce * P.Fill()(self.dtype(x), (1, ), self.factor)
        mean_mul_rev = mean * P.Fill()(self.dtype(x), (1, ), factor_reverse)
        _mean = self.add(mean_mul, mean_mul_rev)

        var_mul = batch_variance * P.Fill()(self.dtype(x), (1, ),self.factor)
        var_mul_rev = variance * P.Fill()(self.dtype(x), (1, ), factor_reverse)
        _variance = self.add(var_mul, var_mul_rev)

        res_y = P.InplaceAssign()(mean, _mean, res_y)
        res_y = P.InplaceAssign()(variance, _variance, res_y)

        res = (res_y, save_mean_reduce, save_variance_reduce)
        return res

class BNTrainingUpdateGrad(Composite):
    def __init__(self, epsilon = 0.0001):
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

        data_adds = self.add(batch_variance, P.Fill()(self.dtype(x), (1, ), self.epsilon))
        data_rsqrt = self.sqrt(data_adds)
        data_rsqrts = self.div(1.0, data_rsqrt)
        rsqrts_broadcast = self.reshape(data_rsqrts, mid_shape)
        x_norm = self.mul(x_sub, rsqrts_broadcast)

        scale_mul = self.mul(grads, x_norm)
        return (self.reduce_sum_scale(scale_mul, axis), self.reduce_sum_grad(grads, axis))

class BNTrainingReduceGrad(Composite):
    def __init__(self, epsilon = 0.0001):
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
        num_rec = 1.0 / P.Fill()(P.DType()(grads), (1, ), num)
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
                 learning_rate=0.01,
                 momentum=0.9,
                 use_nesterov=False,
                 use_locking=False,
                 gradient_scale=1.0):
        super(ApplyMomentum, self).__init__()
        self.learning_rate = learning_rate
        self.momentum = momentum
        # self.use_nesterov = validator.check_type('use_nesterov', use_nesterov, [bool])
        # self.use_locking = validator.check_type('use_locking', use_locking, [bool])
        self.gradient_scale = validator.check_type('gradient_scale', gradient_scale, [float])
        self.fake_output_assign_1 = P.InplaceAssign()
        self.fake_output_assign_1.add_prim_attr("fake_output", True)
        self.fake_output_assign_2 = P.InplaceAssign()
        self.fake_output_assign_2.add_prim_attr("fake_output", True)

    def construct(self, variable, accumulation, gradient):
        gradient = gradient * self.gradient_scale
        momt_accumulation = accumulation * self.momentum
        accumulation_inplace = momt_accumulation + gradient

        # if not self.use_nesterov:
        sum_gradient = accumulation_inplace * self.learning_rate
        variable_inplace = variable - sum_gradient
        # else:
        #     variable_inplace = variable - gradient * self.learning_rate - \
        #         accumulation_inplace * self.momentum * self.learning_rate

        accumulation_inplace = self.fake_output_assign_1(accumulation, accumulation_inplace, accumulation_inplace)
        variable_inplace = self.fake_output_assign_(variable, variable_inplace, variable_inplace)
        return accumulation_inplace, variable_inplace
class BiasAdd(Composite):
    def __init__(self):
        super(BiasAdd, self).__init__()

    def construct(self, x, bias):
        shape = P.Shape()(x)
        if len(shape) == 4:
            bias_shape = (1, P.Shape()(bias)[0], 1, 1) # NCHW
        else:
            bias_shape = (1, P.Shape()(bias)[0])
        res = x + P.Reshape()(bias, bias_shape)
        return res

class EqualCount(Composite):
    def __init__(self):
        super(EqualCount, self).__init__()

    def construct(self, x, y):
        equal_bool = P.Equal()(P.Cast()(x, DT.float32), P.Cast()(y, DT.float32))
        equal_count = P.Cast()(equal_bool, DT.float16)

        axes = (0, )
        res = P.ReduceSum()(equal_count, axes)
        res = P.Cast()(res, P.DType()(x))
        return res

# Black BNTrainingReduce + White BNTrainingReduceGrad + White BNTrainingUpdate + White BNTrainingUpdateGrad
class FusedBatchNorm_4(Cell):
    def __init__(self):
        super(FusedBatchNorm_4, self).__init__()
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode = 1)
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
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode = 1)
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
        y = P._grad_ops.BNTrainingReduceGrad()(dout[0], x, diff_scale, diff_offset, scale, saved_mean, saved_variance)
        return y, diff_scale, diff_offset, zeros_like(mean), zeros_like(variance)

# Unused, backup version
class FusedBatchNorm_2(Cell):
    def __init__(self):
        super(FusedBatchNorm_2, self).__init__()
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode = 1)
        self.bn_training_update = BNTrainingUpdate()

    def construct(self, x, scale, b, mean, variance):
        sum_, square_sum_ = self.bn_training_reduce(x)
        ret = self.bn_training_update(x, sum_, square_sum_, scale, b, mean, variance)
        return ret

    def bprop(self, x, scale, b, mean, variance, out, dout):
        saved_mean = out[1]
        saved_variance = out[2]
        diff_scale, diff_offset = BNTrainingUpdateGrad()(dout[0], x, saved_mean, saved_variance)
        y = P._grad_ops.BNTrainingReduceGrad()(dout[0], x, diff_scale, diff_offset, scale, saved_mean, saved_variance)
        return y, diff_scale, diff_offset, zeros_like(mean), zeros_like(variance)

class ReduceMean(Composite):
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
        avg = 1.0 / P.Fill()(P.DType()(x), (1, ), value_num)
        res = data_sum * avg
        return res

class ReLU(Composite):
    def __init__(self):
        super(ReLU, self).__init__()
        self.max = P.Maximum()

    def construct(self, x):
        return self.max(P.Fill()(P.DType()(x), (1, ), 0.0), x)


class SoftmaxCrossEntropyWithLogits(Composite):
    def __init__(self):
        super(SoftmaxCrossEntropyWithLogits, self).__init__()
        self.max = P.ReduceMax(keep_dims=True)
        self.sum_keep_dims = P.ReduceSum(keep_dims=True)

    def construct(self, features, labels):
        data_max = self.max(features, (1,))
        data_sub = features - data_max
        data_exp = P.Exp()(data_sub)
        data_sum = self.sum_keep_dims(data_exp, (1, ))
        data_div = data_exp / data_sum
        data_log_tmp = P.Log()(data_sum)
        data_log = data_sub - data_log_tmp
        data_mul = labels * data_log
        data_muls = P.Neg()(data_mul)
        loss = P.ReduceSum()(data_muls, (1, ))
        backprop = data_div - labels
        return loss, backprop
    
    def bprop(self, features, labels, out, dout):
        grad = out[1]
        grad = grad * P.ExpandDims()(dout[0], -1)
        return grad, P.ZerosLike()(labels)

class LayerNorm(Composite):
    def __init__(self, begin_norm_axis=1, begin_params_axis=1):
        super(LayerNorm, self).__init__()
        self.begin_norm_axis = validator.check_type('begin_norm_axis', begin_norm_axis, [int])
        self.begin_params_axis = validator.check_type('begin_params_axis', begin_params_axis, [int])
        self.mul = P.Mul()
        self.sum_keep_dims = P.ReduceSum(keep_dims=True)
        self.sum_not_keep_dims = P.ReduceSum(keep_dims=False)
        self.sub = P.Sub()
        self.add = P.TensorAdd()
        self.log = P.Log()
        self.exp = P.Exp()

    def construct(self, input_x, input_gamma, input_beta):
        shape_x = P.Shape()(input_x)

        # Calculate the scaling ratio of the average
        begin_norm_axis = self.begin_norm_axis
        if begin_norm_axis < 0:
            begin_norm_axis += len(shape_x)
        reduce_axis = []
        for i in range(len(shape_x)):
            if i > begin_norm_axis or i == begin_norm_axis:
                reduce_axis.append(i)

        reduce_elts = 1
        for i in reduce_axis:
            reduce_elts *= shape_x[i]
        mean_cof = P.Reciprocal()(P.Fill()(P.DType()(input_x), (1, ), reduce_elts))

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
        epsilon = 1e-12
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

    def bprop(self, input_x, input_gamma, input_beta, out, dout):
        input_mean = out[1]
        input_variance = out[2]
        input_dy = dout[0]
        shape_x = P.Shape()(input_x)
        shape_gamma = P.Shape()(input_gamma)
        shape_mean = P.Shape()(input_mean)
        params_axis = []

        if len(shape_x) != len(shape_gamma):
            sub = len(shape_x) - len(shape_gamma)
            for i in range(sub):
                params_axis.append(i)

        reduce_axis = []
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
                reduce_axis.append(i)
        else:
            reduce_axis.append(len(shape_x) - 1)
        mean_num = 1
        for i in reduce_axis:
            mean_num *= shape_x[i]
        pd_beta = self.sum_not_keep_dims(input_dy, params_axis)
        pd_xl = input_gamma * input_dy
        EPSLON = 1e-12
        var_elta = input_variance + EPSLON
        var_elta_log = self.log(var_elta)
        var_elta_mul = var_elta_log * -0.5
        var_elta_2 = P.Exp()(var_elta_mul)
        pdvar1_mul = var_elta_2 * var_elta_2
        pd_var_1 = pdvar1_mul * var_elta_2
        sub_x_mean = input_x - input_mean
        pdvar_mul1 = pd_xl * sub_x_mean
        pdvar_sum = self.sum_keep_dims(pdvar_mul1, reduce_axis)
        pdvar_mul3 = pdvar_sum * pd_var_1
        pd_var = pdvar_mul3 * -0.5
        pdmean1_sum = self.sum_keep_dims(pd_xl, reduce_axis)
        pdmean1_mul = pdmean1_sum * var_elta_2
        pd_mean_1 = pdmean1_mul * -1.0
        pdmean2_mul1 = sub_x_mean * -2.0
        pdmean2_sum = self.sum_keep_dims(pdmean2_mul1, reduce_axis)
        pdmean2_mul3 = pdmean2_sum * (1 / mean_num)
        pd_mean_2 = pd_var * pdmean2_mul3
        pd_mean = pd_mean_2 + pd_mean_1
        var_elta_2_cast = var_elta_2
        pd_x_1 = var_elta_2_cast * pd_xl
        pdx2_broad = pd_var
        pdx2_mul = pdx2_broad * sub_x_mean
        pd_x_2 = pdx2_mul * (2*(1 / mean_num))
        pd_x_3 = pd_mean * (1 / mean_num)
        pdx_broad = pd_x_3
        pdx_add = pd_x_1 + pd_x_2
        pd_x_ub = pdx_add + pdx_broad
        pd_x = pd_x_ub
        xl_mul = var_elta_2_cast * sub_x_mean
        pdga_mul = input_dy * xl_mul
        pd_gamma_ub = self.sum_not_keep_dims(pdga_mul, params_axis)
        pd_gamma = pd_gamma_ub
        return pd_x, pd_gamma, pd_beta

class LogSoftmax(Composite):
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
        data_max = self.max_keep_dims(input_x, (self.axis, ))
        data_sub = self.sub(input_x, data_max)

        data_exp = self.exp(data_sub)
        data_sum = self.sum_keep_dims(data_exp, (self.axis, ))
        data_log = self.log(data_sum)

        res = self.sub(data_sub, data_log)
        return res

    def bprop(self, input_x, out, dout):
        input_x = out
        input_dy = dout

        data_exp = self.exp(input_x)
        data_sum = self.sum_keep_dims(input_dy, (self.axis, ))
        data_softmax = self.mul(data_exp, data_sum)

        res = self.sub(input_dy, data_softmax)
        return res,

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

        return res,

class Gelu(Composite):
    def __init__(self):
        super(Gelu, self).__init__()

    def construct(self, input_x):
        CSVALUE = 0.044715
        tanh = input_x + input_x * input_x * input_x * CSVALUE
        mul_0 = 1.5957691 * tanh

        mul_0_min = P.Minimum()(mul_0, 0.0)
        right_mul = P.Exp()(mul_0_min)

        mul_0_abs = P.Abs()(mul_0)
        mul_0_abs_neg = P.Neg()(mul_0_abs)

        mul_0_abs_neg_exp = P.Exp()(mul_0_abs_neg)

        mul_0_abs_neg_exp_add = mul_0_abs_neg_exp + 1.0
        left_mul = input_x / mul_0_abs_neg_exp

        res = left_mul * right_mul
        return res

    def bprop(self, x, out, dout):
        input_dy = dout
        input_x = x
        input_y = out
        data_x = input_x
        CSVALUE_5 = 0.3989422804
        val1 = CSVALUE_5
        data_x_sqr = data_x * data_x
        CSVALUE_4 = 0.0535161122
        data_x_sqr_vmul = data_x_sqr * CSVALUE_4
        data_x_sqr_vmul_add1 = data_x_sqr_vmul + val1
        result2 = data_x_sqr_vmul_add1
        val1 = 1.0
        datax_pow = data_x * data_x
        datax_pow1 = datax_pow * data_x
        CSVALUE = 0.044715
        datax_muls_c = datax_pow1 * CSVALUE
        datax_addx = datax_muls_c + data_x
        SQURT = 0.7978846
        datax_muls_s = datax_addx * SQURT
        math_four = datax_muls_s
        input_abs = P.Abs()(input_x)
        power_val = input_abs * (-2.0)
        exp_val = P.Exp()(power_val)
        up_val_tmp = exp_val * input_x
        up_val = input_x -up_val_tmp
        MIN_FP32 = 1.0
        for i in range(126):
            MIN_FP32 /= 2.0
        input_x_tmp = input_abs + MIN_FP32
        down_val_tmp = exp_val + 1.0
        down_val = down_val_tmp * input_x_tmp
        res = up_val / down_val
        tanh_math_four = res
        tanh_math_four_squ = tanh_math_four * tanh_math_four
        val3 = -1.0
        math_four_squ_n = tanh_math_four_squ * val3
        add_compute = math_four_squ_n + val1
        result3 = add_compute * data_x
        tanh_math_four_result = tanh_math_four
        mul_result2_3 = result2 * result3
        mul_compute_1 = tanh_math_four_result + 1
        mul_compute_2 = mul_compute_1 * 0.5
        res_grad = mul_compute_2 + mul_result2_3
        result5 = res_grad
        result_temp1 = result5 * input_dy
        input_y_temp_1 = input_y * 0
        result = result_temp1 + input_y_temp_1
        return result,

run_opt = C.MultitypeFuncGraph("run_opt")

apply_decay = C.MultitypeFuncGraph("apply_decay")

grad_scale = C.MultitypeFuncGraph("grad_scale")

op_add = P.AddN()

@run_opt.register("Function", "Number", "Number", "Tensor", "Tensor", "Tensor")
def _tensor_run_opt(opt, learning_rate, momentum, gradient, weight, moment):
    """Apply momentum optimizer to the weight parameter."""
    success = True
    fake_output = opt(weight, moment, gradient)
    success = F.depend(success, fake_output)
    return success

@apply_decay.register("Number", "Bool", "Tensor", "Tensor")
def tensor_apply_decay(weight_decay, if_apply, weight, gradient):
    """Get grad with weight_decay."""
    if if_apply:
        return op_add((gradient, weight * F.scalar_to_array(weight_decay)))
    return gradient

@grad_scale.register("Number", "Tensor")
def tensor_grad_scale(scale, grad):
    """Get grad with scale."""
    if scale == 1.0:
        return grad
    cast_op = P.Cast()
    type_op = P.DType()
    return grad * cast_op(F.scalar_to_array(scale), type_op(grad))

class Momentum(Optimizer):
    """
    Optimizer that implements the Momentum algorithm.

    Refer to On paper the importance of initialization and momentum in deep learning for more details.

    Args:
        params (list): Parameters to be updated.
        learning_rate (Union[float, Tensor, Iterable]): A value for the learning rate. When the learning_rate is
                                                        Iterable or a Tensor and the dims of the Tensor is 1,
                                                        use dynamic learning rate, then the i-th step will
                                                        take the i-th value as the learning rate.
                                                        When the learning_rate is float or learning_rate is a Tensor
                                                        but the dims of the Tensor is 0, use fixed learning rate.
                                                        Other cases are not supported.
        momentum (float): A floating hyperparameter of the momentum, means momentum for the moving average.
        weight_decay (float): Weight decay (L2 penalty). Default: 0.0.
        loss_scale (float): A floating point value for the loss scale. Default: 1.0.
        decay_filter (Function): A function to determine whether apply weight decay on parameters. Default:
                                 lambda x: 'beta' not in x.name and 'gamma' not in x.name.

    Raises:
        ValueError: If the momentum is less than 0.0.
    """

    def __init__(self, params, learning_rate, momentum, weight_decay=0.0, loss_scale=1.0,
                 decay_filter=lambda x: 'beta' not in x.name and 'gamma' not in x.name):

        super(Momentum, self).__init__(learning_rate, params)
        if isinstance(momentum, float) and momentum < 0.0:
            raise ValueError("momentum should be at least 0.0, but got momentum {}".format(momentum))
        if isinstance(learning_rate, Iterable) or \
                (isinstance(learning_rate, Tensor) and learning_rate.dim() == 1):
            self.dynamic_lr = True
            self.gather = P.GatherV2()
            self.assignadd = P.AssignAdd()
            self.global_step = Parameter(initializer(0, [1], DT.int32), name="global_step")
            self.axis = 0
        else:
            self.dynamic_lr = False
            self.gather = None
            self.assignadd = None
            self.global_step = None
            self.axis = None
        self.momentum = Parameter(momentum, name="momentum")
        self.params = self.parameters
        self.moments = self.params.clone(prefix="moments", init='zeros')
        self.decay_tf = tuple(decay_filter(x) for x in self.parameters)
        self.hyper_map = C.HyperMap()
        self.opt = ApplyMomentum(learning_rate, momentum)
        self.weight_decay = weight_decay * loss_scale
        self.reciprocal_scale = 1.0 / loss_scale
        self.one = Tensor(1, DT.int32)

    def construct(self, grads):
        params = self.params
        moments = self.moments
        if self.weight_decay > 0:
            grads = self.hyper_map(F.partial(apply_decay, self.weight_decay), self.decay_tf, params, grads)
        if self.reciprocal_scale != 1.0:
            grads = self.hyper_map(F.partial(grad_scale, self.reciprocal_scale), grads)
        if self.dynamic_lr:
            lr = self.gather(self.learning_rate, self.global_step, self.axis)
            F.control_depend(lr, self.assignadd(self.global_step, self.one))
        else:
            lr = self.learning_rate
        success = self.hyper_map(F.partial(run_opt, self.opt, lr, self.momentum), grads, params, moments)
        return success
