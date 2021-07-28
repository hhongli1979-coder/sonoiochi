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
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.common.tensor import Tensor
import mindspore.common.dtype as mstype
from mindspore.nn.wrap.loss_scale import TrainOneStepWithLossScaleCell
from mindspore import context, Parameter
from mindspore.context import ParallelMode
from mindspore.nn.wrap.grad_reducer import DistributedGradReducer
from mindspore.communication.management import get_group_size
from mindspore.parallel._utils import _get_enable_parallel_optimizer
from .utils import ClipByGlobalNorm
from .transformer.transformer import default_transformer_config

__all__ = [
    "ParallelTrainOneStepWithLossScaleCell",
    "ParallelTrainPipelineOneStepWithLossScaleCell"
]

_grad_scale = C.MultitypeFuncGraph("_grad_scale")
_shard_grad_scale = C.MultitypeFuncGraph("_shard_grad_scale")
_reciprocal = P.Reciprocal()


@_grad_scale.register("Tensor", "Tensor")
def _tensor_grad_scale(scale, grad):
    return grad * _reciprocal(scale)


@_grad_scale.register("Tensor", "Tensor", "Tensor")
def _tensor_grad_scale_pipeline(scale, grad, accu_grad):
    accu_grad = F.depend(accu_grad, grad)
    new_grad = accu_grad * _reciprocal(scale)
    accu_grad = F.depend(accu_grad, new_grad)
    zeros = F.tensor_mul(accu_grad, 0.0)
    new_grad = F.depend(new_grad, F.assign(accu_grad, zeros))
    return new_grad


@_shard_grad_scale.register("Tensor", "Tensor", "Tensor")
def _tensor_shard_grad_scale_pipeline(scale, grad, accu_grad):
    new_grad = grad * _reciprocal(scale)
    accu_grad = F.depend(accu_grad, new_grad)
    new_grad = F.depend(new_grad, F.assign(accu_grad, F.zeros_like(accu_grad)))
    return new_grad


class ParallelTrainOneStepWithLossScaleCell(TrainOneStepWithLossScaleCell):
    r"""
    Dynamic Loss scale update cell for the parallel training.

    Encapsulation class of global norm for network training. For loss scaling training, the initial loss scaling value
    will be set to be `loss_scale_value`. In each training step, the loss scaling value will be updated by loss
    scaling value/`scale_factor` when there is an overflow. And it will be increased by loss scaling
    value * `scale_factor` if there is no overflow for a continuous `scale_window` steps. This cell is used for Graph
    mode training in which all logic will be executed on device side(Another training mode is normal(non-sink) mode in
    which some logic will be executed on host).

    Args:
        network (Cell): The training network. Note that loss function should have been added.
        optimizer (Optimizer): Optimizer for updating the weights.
        scale_sense (Union[Tensor, Cell]): If this value is Cell type, the loss scaling update logic cell.If this value
                                          is Tensor type, Tensor with shape :math:`()` or :math:`(1,)`.
        enable_global_norm (Bool): Use the global norm. Default: True
        clip_norm (int): The clip norm. Default: 1
        parallel_config (ParallelTransformerParallel): the parallel configure. Default: default_transformer_config

    Inputs:
        - **(*inputs)** (Tuple(Tensor)) - Tuple of input tensors with shape :math:`(N, \ldots)`.

    Outputs:
        Tuple of 3 Tensor, the loss, overflow flag and current loss scaling value.

        - **loss** (Tensor) -  Tensor with shape :math:`()`.
        - **overflow** (Tensor) -  Tensor with shape :math:`()`, type is bool.
        - **loss scaling value** (Tensor) -  Tensor with shape :math:`()`

    Raises:
        TypeError: If dtype of `inputs` or `label` is neither float16 nor float32.

    Supported Platforms:
        ``Ascend`` ``GPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor, Parameter, nn
        >>> from mindspore.ops import operations as P
        >>> from mindspore.nn.wrap.cell_wrapper import WithLossCell
        >>> from mindspore.common import dtype as mstype
        >>>
        >>> class Net(nn.Cell):
        ...     def __init__(self, in_feature, out_feature):
        ...         super(Net, self).__init__()
        ...         self.weight = Parameter(Tensor(np.ones([in_feature, out_feature]).astype(np.float32)),
        ...                                 name='weight')
        ...         self.matmul = P.MatMul()
        ...
        ...     def construct(self, x):
        ...         output = self.matmul(x, self.weight)
        ...         return output
        ...
        >>> size, in_features, out_features = 16, 16, 10
        >>> #1) when the type of scale_sense is Cell:
        >>> net = Net(in_features, out_features)
        >>> loss = nn.MSELoss()
        >>> optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
        >>> net_with_loss = WithLossCell(net, loss)
        >>> manager = nn.DynamicLossScaleUpdateCell(loss_scale_value=2**12, scale_factor=2, scale_window=1000)
        >>> train_network = nn.parallel.ParallelTrainOneStepWithLossScaleCell(net_with_loss, optimizer,
        ...                                                                   scale_sense=manager)
        >>> input = Tensor(np.ones([out_features, in_features]), mindspore.float32)
        >>> labels = Tensor(np.ones([out_features,]), mindspore.float32)
        >>> output = train_network(input, labels)
        >>>
        >>> #2) when the type of scale_sense is Tensor:
        >>> net = Net(in_features, out_features)
        >>> loss = nn.MSELoss()
        >>> optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
        >>> net_with_loss = WithLossCell(net, loss)
        >>> inputs = Tensor(np.ones([size, in_features]).astype(np.float32))
        >>> label = Tensor(np.zeros([size, out_features]).astype(np.float32))
        >>> scaling_sens = Tensor(np.full((1), np.finfo(np.float32).max), dtype=mstype.float32)
        >>> train_network = nn.parallel.ParallelTrainOneStepWithLossScaleCell(net_with_loss, optimizer,
        ...                                                                   scale_sense=scaling_sens)
        >>> output = train_network(inputs, label)
    """

    def __init__(self,
                 network,
                 optimizer,
                 scale_sense=None,
                 enable_global_norm=True,
                 clip_norm=1.0,
                 parallel_config=default_transformer_config):
        super(ParallelTrainOneStepWithLossScaleCell,
              self).__init__(network, optimizer, scale_sense)
        if not isinstance(clip_norm, float):
            raise TypeError("clip norm must be a float value.")

        self.network = network
        self.config = parallel_config
        self.weights = optimizer.parameters
        self.optimizer = optimizer
        self.enable_global_norm = enable_global_norm
        self.clip = None
        if enable_global_norm:
            self.clip = ClipByGlobalNorm(params=self.weights,
                                         clip_norm=clip_norm,
                                         parallel_config=parallel_config)

    def construct(self, *args):
        """Defines the computation performed."""
        weights = self.weights
        # Forward process
        loss = self.network(*args)
        scaling_sens = self.scale_sense

        # alloc status and clear should be right before grad operation
        status, scaling_sens = self.start_overflow_check(loss, scaling_sens)
        scaling_sens_filled = C.ones_like(loss) * F.cast(scaling_sens, F.dtype(loss))
        # Backward process using loss scale
        grads = self.grad(self.network,
                          weights)(*args,
                                   scaling_sens_filled)

        # apply grad reducer on grads
        grads = self.grad_reducer(grads)
        grads = self.hyper_map(
            F.partial(_grad_scale, scaling_sens), grads)

        if self.enable_global_norm:
            grads = self.clip(grads)

        # Check whether overflow
        cond = self.get_overflow_status(status, grads)
        overflow = self.process_loss_scale(cond)
        # If overflow, surpass weights update
        # if not, update weights
        if overflow:
            succ = False
        else:
            succ = self.optimizer(grads)
        return F.depend(loss, succ), cond, scaling_sens


class ParallelTrainPipelineOneStepWithLossScaleCell(Cell):
    """
    Encapsulation class of transformer network training.

    Append an optimizer to the training network after that the construct
    function can be called to create the backward graph.

    Args:
        network (Cell): The training network. Note that loss function should have been added.
        optimizer (Optimizer): Optimizer for updating the weights.
        scale_sense (Cell): Cell to do the loss scale. Default: None.
    """

    def __init__(self, network, optimizer, scale_sense=None, enable_global_norm=True,
                 clip_norm=1.0, parallel_config=default_transformer_config):
        super(ParallelTrainPipelineOneStepWithLossScaleCell, self).__init__(auto_prefix=False)
        self.network = network
        self.network.add_flags(defer_inline=True)
        self.weights = optimizer.parameters
        self.accu_grads = self.weights.clone(prefix="accu_grads", init="zeros")
        self.optimizer = optimizer
        self.enable_global_norm = enable_global_norm
        self.grad = C.GradOperation(get_by_list=True,
                                    sens_param=True)
        self.reducer_flag = False
        self.allreduce = P.AllReduce()
        self.parallel_mode = context.get_auto_parallel_context("parallel_mode")
        if self.parallel_mode in [ParallelMode.DATA_PARALLEL, ParallelMode.HYBRID_PARALLEL]:
            self.reducer_flag = True
        self.grad_reducer = F.identity
        self.degree = 1
        if self.reducer_flag:
            self.degree = get_group_size()
            self.grad_reducer = DistributedGradReducer(optimizer.parameters, False, self.degree)
        self.is_distributed = (self.parallel_mode != ParallelMode.STAND_ALONE)
        self.cast = P.Cast()
        self.alloc_status = P.NPUAllocFloatStatus().add_prim_attr("_side_effect_flag", False)
        self.get_status = P.NPUGetFloatStatus().add_prim_attr("_side_effect_flag", False)
        self.clear_before_grad = P.NPUClearFloatStatus().add_prim_attr("_side_effect_flag", False)
        self.reduce_sum = P.ReduceSum(keep_dims=False)
        self.base = Tensor(1, mstype.float32)
        self.less_equal = P.LessEqual()
        self.hyper_map = C.HyperMap()
        self.loss_scale = None
        self.reshape = P.Reshape()
        self.loss_scaling_manager = scale_sense
        if scale_sense:
            self.loss_scale = Parameter(Tensor(scale_sense.get_loss_scale(), dtype=mstype.float32),
                                        name="loss_scale")
        if enable_global_norm:
            self.clip = ClipByGlobalNorm(params=self.weights,
                                         clip_norm=clip_norm,
                                         parallel_config=parallel_config)
        self.micro_size = parallel_config.micro_size
        self.opt_shard = _get_enable_parallel_optimizer()

    @C.add_flags(has_effect=True)
    def construct(self, *args):
        """Defines the computation performed."""
        # TODO support sense=None?
        weights = self.weights
        loss = self.network(*args)
        scaling_sens = self.loss_scale
        scaling_sens = self.reshape(scaling_sens, (1,))
        # alloc status and clear should be right before grad operation
        init = self.alloc_status()
        status_clear = self.clear_before_grad(init)
        grads = self.grad(self.network, weights)(*args,
                                                 self.cast(scaling_sens / self.micro_size,
                                                           mstype.float32))
        init = F.depend(init, grads)
        get_status = self.get_status(init)
        init = F.depend(init, get_status)
        flag_sum = self.reduce_sum(init, (0,))
        loss = F.depend(loss, status_clear)
        # apply grad reducer on grads
        if self.opt_shard:
            grads = self.grad_reducer(grads)
            grads = self.hyper_map(F.partial(_shard_grad_scale, scaling_sens * self.degree), grads, self.accu_grads)
        else:
            accu_grads = self.grad_reducer(self.accu_grads)
            grads = self.hyper_map(F.partial(_grad_scale, scaling_sens * self.degree), grads, accu_grads)
        if self.enable_global_norm:
            grads = self.clip(grads)
        if self.is_distributed:
            # sum overflow flag over devices
            flag_reduce = self.allreduce(flag_sum)
            cond = self.less_equal(self.base, flag_reduce)
        else:
            cond = self.less_equal(self.base, flag_sum)
        overflow = self.loss_scaling_manager(self.loss_scale, cond)
        if overflow:
            succ = False
        else:
            succ = self.optimizer(grads)
        ret = (loss, overflow, scaling_sens)
        return F.depend(ret, succ)
