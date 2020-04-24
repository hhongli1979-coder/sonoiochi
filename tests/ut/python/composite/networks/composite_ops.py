import mindspore.ops.composite as C
import mindspore.common.dtype as DT
from mindspore import Tensor, Parameter
from mindspore.nn import Cell, Composite
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops.functional import stop_gradient
from mindspore._checkparam import ParamValidator as validator
from mindspore._checkparam import Rel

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
        res_y = self.add(self.mul(multiplier, x), addend)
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
        self.reshape = P.Reshape()
        self.sqrt = P.Sqrt()
        self.dtype = P.DType()
        self.shape = P.Shape()
        self.reduce_sum = P.ReduceSum()

    def construct(self, grads, x, batch_mean, batch_variance):
        shape_x = self.shape(x)
        mid_shape = (1, shape_x[1], 1, 1)
        axis = [0, 2, 3]
        batch_mean_inverse = self.mul(batch_mean, -1)
        input_mean = self.reshape(batch_mean_inverse, mid_shape)
        x_sub = x + input_mean

        data_adds = batch_variance + P.Fill()(self.dtype(x), (1, ), self.epsilon)
        data_rsqrt = self.sqrt(data_adds)
        data_rsqrts = 1.0 / data_rsqrt
        rsqrts_broadcast = self.reshape(data_rsqrts, mid_shape)
        x_norm = self.mul(x_sub, rsqrts_broadcast)

        scale_mul = self.mul(grads, x_norm)
        return (self.reduce_sum(scale_mul, axis), self.reduce_sum(grads, axis))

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
        self.fake_output_assign = P.InplaceAssign()
        self.fake_output_assign.add_prim_attr("fake_output", True)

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
        gradient = P.InplaceAssign()(accumulation, accumulation_inplace, gradient)
        return self.fake_output_assign(variable, variable_inplace, gradient)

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

class FusedBatchNorm(Composite):
    def __init__(self,
                 mode=0,
                 epsilon=1e-5,
                 momentum=0.1):
        super(FusedBatchNorm, self).__init__()
        self.mode = validator.check_integer('mode', mode, [0, 1], Rel.IN)
        self.epsilon = validator.check_number_range('epsilon', epsilon, 0, 1, Rel.INC_RIGHT)
        self.momentum = validator.check_number_range('momentum', momentum, 0, 1, Rel.INC_BOTH)

    def construct(self, x, scale, b, moving_mean, moving_variance):
        axes = (3, 2, 0) # NCHW
        # axes = (2, 1, 0) # NHWC

        shape = P.Shape()(x)
        value_num = 1
        for axis in axes:
            value_num *= shape[axis]
        # value_num = 4.0 * 4.0 * 16.0 # NCHW

        avg_num = 1.0 / P.Fill()(P.DType()(x), (1, ), value_num)

        data_square = P.Pow()(x, 2.0)

        # cal mean
        data_sum = P.ReduceSum()(x, axes)
        data_square_sum = P.ReduceSum()(data_square, axes)

        data_mean = data_sum * avg_num
        data_square_mean = data_square_sum * avg_num
        data_mean_square = P.Pow()(data_mean, 2.0)

        # cal variance
        data_variance = data_square_mean - data_mean_square

        def update_by_moving_average(hat_z, z, momentum):
            run = hat_z * momentum
            now = z * (1.0 - momentum)
            return run + now

        _moving_mean = update_by_moving_average(moving_mean, data_mean, self.momentum)
        _moving_variance = update_by_moving_average(moving_variance,
                                                   data_variance, self.momentum)

        # var + eps
        veps_no_bc = data_variance + self.epsilon

        # rsqrt(var + eps)
        rsveps_no_bc = P.Rsqrt()(veps_no_bc)

        # -mean
        mean2_no_bc = P.Neg()(data_mean)

        mid_shape = (1, shape[1], 1, 1)

        # scale * (x + mean) / sqrt(var + eps) + b
        dmean = x + P.Reshape()(mean2_no_bc, mid_shape) # broadcast result error
        dmsve = dmean * P.Reshape()(rsveps_no_bc, mid_shape)

        dmsveg = dmsve * P.Reshape()(scale, mid_shape)
        outs = dmsveg + P.Reshape()(b, mid_shape)

        outs = P.InplaceAssign()(moving_mean, _moving_mean, outs)
        outs = P.InplaceAssign()(moving_variance, _moving_variance, outs)
        return outs

class Mean(Composite):
    def __init__(self,
                 axis,
                 keep_dims=True):
        super(Mean, self).__init__()
        validator.check_type('axis', axis, [int, tuple, list])
        if isinstance(axis, int):
            axis = list(axis)
        self.axis = axis
        self.keep_dims = validator.check_type('keep_dims', keep_dims, [bool])
        self.sum = P.ReduceSum(self.keep_dims)

    def construct(self, x):
        shape = P.Shape()(x)
        value_num = 1
        for i in self.axis:
            value_num *= shape[i]

        data_sum = self.sum(x, self.axis)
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


