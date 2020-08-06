import numpy as np

from mindspore.common import dtype as mstype
from mindspore.common.initializer import initializer
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
from mindspore._checkparam import Validator as validator
from mindspore._checkparam import Rel
from .optimizer import Optimizer


def find_moments_of_params(params, moments, prefix):
    out = ()
    for i in params:
        for j in moments:
            if j.name == prefix + "." + i.name:
                out = out + (j,)
    return out


_loop_up_update = C.MultitypeFuncGraph("_loop_up_update")
@_loop_up_update.register("Tensor", "Tensor", "Tensor")
def _loop_up_update(sparse_state, dense_state, index):
    op_gatherv2 = P.GatherV2()
    return F.assign(dense_state, op_gatherv2(sparse_state, index, 0))


_scatter_nd_update = C.MultitypeFuncGraph("_scatter_nd_update")
@_scatter_nd_update.register("Tensor", "Tensor", "Tensor")
def _scatter_nd_update(sparse_state, dense_state, index):
    op_scatter = P.ScatterNdUpdate()
    return op_scatter(sparse_state, index, dense_state)


@_ftrl_opt.register("Function", "Number", "Number", "Number", "Tensor", "Tensor", "Tensor", "Tensor",
                    "Tensor", "Bool")
def _tensor_run_opt(opt, l1, l2, lr_power, learning_rate, linear, gradient, weight, moment, ps_parameter):
    """Apply ftrl optimizer to the weight parameter."""
    success = True
    if ps_parameter:
        op_shape = P.Shape()
        _ps_pull = P.Pull()
        _ps_push = P.Push("Ftrl", [0, 1, 2])
        success = F.depend(success, _ps_pull(_ps_push((gradient, learning_rate, l1, l2, lr_power),
                                                      (op_shape(weight), op_shape(moment), op_shape(linear))), weight))
    else:
        success = F.depend(success, opt(weight, moment, linear, gradient, learning_rate, l1, l2, lr_power))
    return success


class SparseFTRL(Optimizer):
    def __init__(self, params, sparse_tables, dense_tables, initial_accum=0.1, learning_rate=0.001, lr_power=-0.5, l1=0.0, l2=0.0,
                 use_locking=False, loss_scale=1.0, weight_decay=0.0):
        super(FTRL, self).__init__(learning_rate, params, weight_decay, loss_scale=loss_scale)
        if self.dynamic_lr or self.is_group_lr:
            raise ValueError('Dynamic learning rate or group learning rate is currently not supported.')
        _check_param(initial_accum, lr_power, l1, l2, use_locking, self.cls_name)
        self.moments = self.parameters.clone(prefix="moments", init=initial_accum)
        self.linear = self.parameters.clone(prefix="linear", init='zeros')
        self.l1 = l1
        self.l2 = l2
        self.lr_power = lr_power
        if not self.is_group:
            self.decay_flags = tuple((lambda: True)() for x in self.parameters)
        self.hyper_map = C.HyperMap()
        self.opt = P.ApplyFtrl(use_locking=use_locking)
        
        self.sparse_moments = sparse_tables.clone(prefix="moments", init=initial_accum)
        self.sparse_linear = sparse_tables.clone(prefix="linear", init='zeros')
        self.dense_moments = find_moments_of_params(dense_tables, self.moments, "moments")
        self.dense_linear = find_moments_of_params(dense_tables, self.linear, "linear")
        self.sparse_tables = sparse_tables
        self.dense_tables = dense_tables
        self.reshape = P.Reshape()

    def construct(self, grads, indices):
        params = self.parameters
        moments = self.moments
        linear = self.linear
        grads = self.decay_weight(grads)
        grads = self.scale_grad(grads)
        lr = self.get_lr()
        # update dense moments
        F.control_depend(F.partial(_loop_up_state, self.sparse_moments, indices, self.dense_moments), lr)
        F.control_depend(F.partial(_loop_up_state, self.sparse_linear, indices, self.dense_linear), lr)
        success = self.map_(F.partial(_ftrl_opt, self.opt, self.l1, self.l2, self.lr_power, lr),
                            linear, grads, params, moments, self.ps_parameters)
        new_indices = self.reshape(indices, (-1, 1))
        # update sparse moments and parameters
        F.control_depend(success, F.partial(_scatter_nd_update, self.sparse_moments, new_indices, self.dense_moments))
        F.control_depend(success, F.partial(_scatter_nd_update, self.sparse_linear, new_indices, self.dense_linear))
        F.control_depend(success, F.partial(_scatter_nd_update, self.sparse_tables, new_indices, self.dense_tables))
        return success


_adam_opt = C.MultitypeFuncGraph("adam_opt")

@_adam_opt.register("Function", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor",
                    "Tensor", "Tensor", "Tensor", "Bool")
def _run_opt_with_one_number(opt, beta1_power, beta2_power, beta1, beta2, eps, lr, gradient, params,
                             moment1, moment2, ps_parameter):
    """Apply adam optimizer to the weight parameter using Tensor."""
    success = True
    if ps_parameter:
        op_shape = P.Shape()
        _ps_pull = P.Pull()
        _ps_push = P.Push("Adam", [0, 1, 2])
        success = F.depend(success, _ps_pull(_ps_push((beta1_power, beta2_power, lr, beta1, beta2, eps, gradient),
                                                      (op_shape(params), op_shape(moment1), op_shape(moment2))),
                                             params))
    else:
        success = F.depend(success, opt(params, moment1, moment2, beta1_power, beta2_power, lr, beta1, beta2,
                                        eps, gradient))
    return success


class SparseAdam(Optimizer):     
    def __init__(self, params, sparse_tables, dense_tables, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False,
                    use_nesterov=False, weight_decay=0.0, loss_scale=1.0):
        super(Adam, self).__init__(learning_rate, params, weight_decay, loss_scale)
        _check_param_value(beta1, beta2, eps, self.cls_name)
        validator.check_value_type("use_locking", use_locking, [bool], self.cls_name)
        validator.check_value_type("use_nesterov", use_nesterov, [bool], self.cls_name)

        self.beta1 = Tensor(beta1, mstype.float32)
        self.beta2 = Tensor(beta2, mstype.float32)
        self.beta1_power = Parameter(initializer(1, [1], mstype.float32), name="beta1_power")
        self.beta2_power = Parameter(initializer(1, [1], mstype.float32), name="beta2_power")
        self.eps = Tensor(eps, mstype.float32)

        self.moment1 = self.parameters.clone(prefix="moment1", init='zeros')
        self.moment2 = self.parameters.clone(prefix="moment2", init='zeros')

        self.hyper_map = C.HyperMap()
        self.opt = P.Adam(use_locking, use_nesterov)

        self.sparse_moment1 = sparse_tables.clone(prefix="moment1", init='zeros')
        self.sparse_moment2 = sparse_tables.clone(prefix="moment2", init='zeros')
        self.dense_moment1 = find_moments_of_params(dense_tables, self.moment1, "moment1")
        self.dense_moment2 = find_moments_of_params(dense_tables, self.moment2, "moment2")
        self.sparse_tables = sparse_tables
        self.dense_tables = dense_tables
        self.reshape = P.Reshape()

    def construct(self, gradients, indices):
        params = self.parameters
        moment1 = self.moment1
        moment2 = self.moment2
        gradients = self.decay_weight(gradients)
        gradients = self.scale_grad(gradients)
        lr = self.get_lr()
        # update dense moments
        F.control_depend(F.partial(_loop_up_state, self.sparse_moment1, indices, self.dense_moment1), lr)
        F.control_depend(F.partial(_loop_up_state, self.sparse_moment2, indices, self.dense_moment2), lr)
        beta1_power = self.beta1_power * self.beta1
        self.beta1_power = beta1_power
        beta2_power = self.beta2_power * self.beta2
        self.beta2_power = beta2_power
        if self.is_group_lr:
            success = self.map_(F.partial(_adam_opt, self.opt, beta1_power, beta2_power,
                                            self.beta1, self.beta2, self.eps),
                                lr, gradients, params, moment1, moment2, self.ps_parameters)
        else:
            success = self.map_(F.partial(_adam_opt, self.opt, beta1_power, beta2_power,
                                            self.beta1, self.beta2, self.eps, lr),
                                gradients, params, moment1, moment2, self.ps_parameters)
        new_indices = self.reshape(indices, (-1, 1))
        # update sparse moments and parameters
        F.control_depend(success, F.partial(_scatter_nd_update, self.sparse_moment1, new_indices, self.dense_moment1))
        F.control_depend(success, F.partial(_scatter_nd_update, self.sparse_moment2, new_indices, self.dense_moment2))
        F.control_depend(success, F.partial(_scatter_nd_update, self.sparse_tables, new_indices, self.dense_tables))
        return success
