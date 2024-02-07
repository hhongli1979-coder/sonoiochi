# Copyright 2023 Huawei Technologies Co., Ltd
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
"""Cell of auto parallel"""
from __future__ import absolute_import
from __future__ import division

from mindspore.nn.cell import Cell
from mindspore.ops.operations.comm_ops import AllGather
from mindspore.communication import GlobalComm
from mindspore.common import jit, Tensor, Parameter
from mindspore.ops.operations._inner_ops import Send, Receive
from mindspore import context
from mindspore.common.api import _get_parameter_layout
from mindspore.parallel._utils import _is_in_auto_parallel_mode
from mindspore import _checkparam as validator
from mindspore.ops import functional as F
from mindspore import log as logger

_ALLGATHER_CELL = None


class AllGatherCell(Cell):
    """
    Allgather cell, used in model parallel scenario.
    To allgather the selected parameter slice from each device.
    """
    def __init__(self, group):
        super(AllGatherCell, self).__init__(auto_prefix=False)

        self.allgather = AllGather(group)
        self.add_flags(skip_auto_parallel_compile=True)

    @jit()
    def construct(self, x):
        x = self.allgather(x)

        return x


class SaveOptShardCkptCell(Cell):
    """
    Allgather cell, used in optimizer parallel scenario.
    Firstly gather the tensor to original layout in the specified device group.
    Then gather the whole parameter slices from all devices.

    Note:
        This could be optimized later with less communication consumption.
    """
    def __init__(self, group):
        super(SaveOptShardCkptCell, self).__init__(auto_prefix=False)
        self.allgather1 = AllGather(group)
        self.allgather2 = AllGather()
        self.add_flags(skip_auto_parallel_compile=True)

    def construct(self, x):
        x = self.allgather1(x)
        x = self.allgather2(x)

        return x


class SharedParameterSyncCell(Cell):
    """
    Pipeline parallel shared parameter synchronize cell, used in pipeline parallel inference scenario.
    Some parameter are shared between difference pipeline stages. For example, embedding table is shared
    by word embedding layer and lm head layer.
    """

    def __init__(self, param, is_send, peer_rank, sr_tag):
        super().__init__()
        validator.check_isinstance("param", param, Parameter)
        self.param = param
        self.is_send = is_send
        self.ret = Tensor([0])

        if self.is_send:
            self.send = Send(sr_tag=sr_tag, dest_rank=peer_rank)
        else:
            self.receive = Receive(sr_tag=sr_tag, src_rank=peer_rank, shape=param.shape, dtype=param.dtype)

    def construct(self):
        if self.is_send:
            out = self.send(self.param)
            return F.depend(self.ret, out)

        self.param = self.receive(self.ret)
        return F.depend(self.ret, self.param)


def get_allgather_cell(group, need_merge_twice=False):
    """Get AllGatherCell object."""
    global _ALLGATHER_CELL
    if need_merge_twice:
        _ALLGATHER_CELL = SaveOptShardCkptCell(group)
    else:
        if group:
            _ALLGATHER_CELL = AllGatherCell(group)
        else:
            _ALLGATHER_CELL = AllGatherCell(GlobalComm.WORLD_COMM_GROUP)
    return _ALLGATHER_CELL


def destroy_allgather_cell():
    """Destroy AllGatherCell object."""
    global _ALLGATHER_CELL
    if _ALLGATHER_CELL:
        _ALLGATHER_CELL = None


def _sync_params(net, name, param, layout):
    """synchronize single parameter"""
    if len(layout) < 10:
        logger.info("The layout dict does not contain the pipeline_shared_param info %s", name)
        return

    if not layout[6]:
        return

    if name in net.parallel_parameter_merge_net_dict:
        sync_net = net.parallel_parameter_merge_net_dict[name]
    else:
        is_send = layout[7]
        peer_rank = layout[8]
        sr_tag = layout[9]
        sync_net = SharedParameterSyncCell(param, is_send, peer_rank, sr_tag)
        net.parallel_parameter_merge_net_dict[name] = sync_net
    sync_net()


def sync_pipeline_shared_parameters(net):
    """synchronize pipeline parallel shared parameters."""
    layout_dict = net.parameter_layout_dict
    if _is_in_auto_parallel_mode() and not layout_dict:
        layout_dict = _get_parameter_layout()

    # switch to standalone mode
    parallel_mode = context.get_auto_parallel_context("parallel_mode")
    full_batch = context.get_auto_parallel_context("full_batch")
    context.set_auto_parallel_context(parallel_mode="stand_alone", full_batch=False)

    # synchronize shared parameter
    for name, param in net.parameters_and_names():
        if name in layout_dict:
            _sync_params(net, name, param, layout_dict[name])

    # restore parallel context
    context.set_auto_parallel_context(parallel_mode=parallel_mode, full_batch=full_batch)
