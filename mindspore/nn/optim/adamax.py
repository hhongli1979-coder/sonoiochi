"""adamax"""
from typing import Iterable
from mindspore.ops import functional as F, composite as C, operations as P
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
import mindspore.common.dtype as mstype
from mindspore.common import Tensor
from .optimizer import Optimizer, apply_decay, grad_scale
import numpy as np

adamax_opt = C.MultitypeFuncGraph("adamax_opt")

@adamax_opt.register("Function", "Number", "Number", "Number", "Number", "Tensor", "Tensor", "Tensor", "Tensor")
def _tensor_run_opt(opt, learning_rate, beta1, beta2, step, gradient, weight, accumulation1, accumulation2):
    """Apply adamax optimizer to the weight parameter."""
    success = True
    success = F.depend(success, opt(weight, accumulation1, accumulation2, learning_rate, beta1, beta2, gradient, step))
    return success

@adamax_opt.register("Function", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor")
def _tensor_run_opt_ext(opt, learning_rate, beta1, beta2, step, gradient, weight, accumulation1, accumulation2):
    """Apply adamax optimizer to the weight parameter using Tensor."""
    success = True
    success = F.depend(success, opt(weight, accumulation1, accumulation2, learning_rate, beta1, beta2, gradient, step))
    return success

@adamax_opt.register("Function", "Tensor", "Number", "Number", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor")
def _tensor_run_opt_dyn(opt, learning_rate, beta1, beta2, step, gradient, weight, accumulation1, accumulation2):
    """Apply adamax optimizer to the weight parameter using dynamic learning rate."""
    success = True
    success = F.depend(success, opt(weight, accumulation1, accumulation2, learning_rate, beta1, beta2, gradient, step))
    return success

class Adamax(Optimizer):
    """
    Args:
        params (list): Parameters to be updated.
        learning_rate (Union[float, Tensor, Iterable]): A value for the learning rate. When the learning_rate is
                                                        Iterable or a Tensor and the dims of the Tensor is 1,
                                                        use dynamic learning rate, then the i-th step will
                                                        take the i-th value as the learning rate.
                                                        When the learning_rate is float or learning_rate is a Tensor
                                                        but the dims of the Tensor is 0, use fixed learning rate.
                                                        Other cases are not supported.
        weight_decay (float): Weight decay (L2 penalty). Default: 0.0.
        loss_scale (float): A floating point value for the loss scale. Default: 1.0.
        decay_filter (Function): A function to determine whether apply weight decay on parameters. Default:
                                 lambda x: 'beta' not in x.name and 'gamma' not in x.name.
        beta1 = 0.9(float) - Exponential decay rate.
        beta2 = 0.999 (float) - Exponential decay rate.
    """     
    def __init__(self, params, learning_rate, beta1, beta2, steps, weight_decay=0.0, loss_scale=1.0,
                 decay_filter=lambda x: 'beta' not in x.name and 'gamma' not in x.name):
        super(Adamax, self).__init__(learning_rate, params)
        if isinstance(beta1, float) and (beta1 < 0.0 or beta1 >= 1.0):
            raise ValueError("beta1 should be at least 0 and less than 1.0, but got beta1 {}".format(beta1))
        if isinstance(learning_rate, Iterable) or \
                (isinstance(learning_rate, Tensor) and learning_rate.dim() == 1):
            self.dynamic_lr = True
            self.gather = P.GatherV2()
            self.assignadd = P.AssignAdd()
            self.global_step = Parameter(initializer(0, [1], mstype.int32), name="global_step")
            self.axis = 0
        else:
            self.dynamic_lr = False
            self.gather = None
            self.assignadd = None
            self.global_step = None
            self.axis = None
        self.gather = P.GatherV2()
        self.assignadd = P.AssignAdd()
        self.global_step_adamx = Parameter(initializer(0, [1], mstype.int32), name="global_step_adamx")
        self.axis = 0
        self.beta1 = Parameter(beta1, name="beta1")
        self.beta2 = Parameter(beta2, name="beta2")
        self.params = self.parameters
        self.accumulation1 = self.params.clone(prefix="accumulation1", init='zeros')
        self.accumulation2 = self.params.clone(prefix="accumulation2", init='zeros')
        self.decay_tf = tuple(decay_filter(x) for x in self.parameters)
        self.hyper_map = C.HyperMap()
        self.opt = P.ApplyAdaMax()
        self.weight_decay = weight_decay * loss_scale
        self.reciprocal_scale = 1.0 / loss_scale
        self.one = Tensor(1, mstype.int32)
        self.steps = Parameter(steps, name="steps")

    def construct(self, grads):
        params = self.params
        accumulation1 = self.accumulation1
        accumulation2 = self.accumulation2
        if self.weight_decay > 0:
            grads = self.hyper_map(F.partial(apply_decay, self.weight_decay), self.decay_tf, params, grads)
        if self.reciprocal_scale != 1.0:
            grads = self.hyper_map(F.partial(grad_scale, self.reciprocal_scale), grads)
        if self.dynamic_lr:
            lr = self.gather(self.learning_rate, self.global_step, self.axis)
            F.control_depend(lr, self.assignadd(self.global_step, self.one))
        else:
            lr = self.learning_rate
        step = self.gather(self.steps, self.global_step_adamx, self.axis)
        F.control_depend(step, self.assignadd(self.global_step_adamx, self.one))
        success = self.hyper_map(F.partial(adamax_opt, self.opt, lr, self.beta1, self.beta2, step), grads, params, accumulation1, accumulation2)
        return success
