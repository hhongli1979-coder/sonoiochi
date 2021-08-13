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
"""
Utils function for the parallel training.
This is an experimental interface that is subject to change and/or deletion.
"""
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.ops import functional as F
import mindspore.common.dtype as mstype
from mindspore import context
from mindspore.common.tensor import Tensor
from mindspore.context import ParallelMode
from mindspore.parallel._auto_parallel_context import auto_parallel_context
from mindspore.parallel._utils import _get_parallel_mode
from mindspore.communication.management import get_rank, get_group_size, create_group


_get_square_sum = C.MultitypeFuncGraph("_get_square_sum")


@_get_square_sum.register("Tensor", "Number")
def _get_square_sum_func(grad, value):
    norm = P.ReduceSum(False)(F.square(grad), ()) / value
    norm = F.expand_dims(F.cast(norm, mstype.float32), 0)
    return norm


_apply_global_norm = C.MultitypeFuncGraph("apply_global_norm")


@_apply_global_norm.register("Tensor", "Tensor", "Tensor")
def _apply_global_norm_func(clip_norm, global_norm, grad):
    grad = grad * clip_norm / global_norm
    return grad


def _get_model_parallel_group(mp):
    """

    Calculate the communication group of model parallel dim in one pipeline stage

    """
    rank = get_rank()
    stage_nums = auto_parallel_context().get_pipeline_stages()
    device_nums = get_group_size()
    per_stage_device_nums = device_nums // stage_nums
    stage_id = rank // per_stage_device_nums
    local_stage_rank_id = rank % per_stage_device_nums
    index = local_stage_rank_id // mp
    group = range(0, mp)
    rank_str_list = [str(x + index * mp + stage_id * per_stage_device_nums) for x in group]
    rank_list_str = "-".join(rank_str_list)
    rank_list = [x + index * mp + stage_id * per_stage_device_nums for x in group]
    return rank_list, rank_list_str


def _get_pipeline_group():
    """

    Calculate the communication group between all pipeline stages

    """
    rank = get_rank()
    stage_nums = auto_parallel_context().get_pipeline_stages()
    device_nums = get_group_size()
    per_stage_device_nums = device_nums // stage_nums
    local_stage_rank_id = rank % per_stage_device_nums
    group = range(0, stage_nums)
    rank_list = [local_stage_rank_id + x * per_stage_device_nums for x in group]
    rank_str_list = [str(local_stage_rank_id + x * per_stage_device_nums) for x in group]
    rank_list_str = "-".join(rank_str_list)
    return rank_list, rank_list_str


class _GlobalNorm(nn.Cell):
    """
    Calculate the global norm value of given tensors
    """

    def __init__(self, params, config):
        super(_GlobalNorm, self).__init__()
        self.hyper_map = C.HyperMap()
        self.parallel_mode = _get_parallel_mode()
        self.standalone_flag = self.parallel_mode is ParallelMode.STAND_ALONE
        self.is_pipeline = (config.pipeline_stage > 1)

        if self.is_pipeline:
            group_size = config.model_parallel
            group_list, group_name = _get_model_parallel_group(config.model_parallel)
            create_group(group_name, group_list)
            self.allreduce = P.AllReduce(group=group_name)
            pipeline_group_list, pipeline_group_name = _get_pipeline_group()
            create_group(pipeline_group_name, pipeline_group_list)
            self.allreduce2 = P.AllReduce(group=pipeline_group_name)
        else:
            if not self.standalone_flag:
                group_size = get_group_size()
            else:
                group_size = 1

        if config.vocab_emb_dp:
            self.allreduce_filter = tuple("projection.bias" not in x.name and "layernorm" not in x.name
                                          and "embedding_table" not in x.name for x in params)
        else:
            self.allreduce_filter = tuple("projection.bias" not in x.name and "layernorm" not in x.name
                                          and "position_embedding.embedding_table" not in x.name for x in params)

        self.allreduce_group_size = ()
        if self.standalone_flag:
            self.allreduce_group_size = (1.0 for _ in range(len(self.allreduce_filter)))
        else:
            for x in params:
                if "projection.bias" not in x.name and "layernorm" not in x.name and "embedding_table" not in x.name:
                    self.allreduce_group_size = self.allreduce_group_size + (1.0,)
                elif "embedding_table" not in x.name:
                    self.allreduce_group_size = self.allreduce_group_size + (group_size * 1.0,)
                else:
                    if not config.vocab_emb_dp and "position_embedding.embedding_table" not in x.name \
                            and "top_query_embedding_table" not in x.name:
                        self.allreduce_group_size = self.allreduce_group_size + (config.dp * 1.0,)
                    else:
                        self.allreduce_group_size = self.allreduce_group_size + (group_size * 1.0,)

    def construct(self, grads):
        """Calculate global norm construct"""
        square_sum = self.hyper_map(_get_square_sum, grads, self.allreduce_group_size)
        square_reduce_sum = F.addn(square_sum)
        if not self.standalone_flag:
            if self.is_pipeline:
                stage_square_reduce_sum = self.allreduce(square_reduce_sum)
                global_square_reduce_sum = self.allreduce2(stage_square_reduce_sum)
            else:
                global_square_reduce_sum = P.AllReduce()(square_reduce_sum)
            global_norms = F.sqrt(global_square_reduce_sum)
        else:
            global_norms = F.sqrt(square_reduce_sum)
        return global_norms


class _ClipByGlobalNorm(nn.Cell):
    """
        Clip grads by global norm
    """
    def __init__(self, params, parallel_config, clip_norm=1.0):
        super(_ClipByGlobalNorm, self).__init__()
        # According to the parallel mode, enabling the parallel global norm or not
        self.parallel_mode = context.get_auto_parallel_context("parallel_mode")
        self.global_norm = _GlobalNorm(params, parallel_config)
        self.clip_norm = Tensor([clip_norm], mstype.float32)
        self.hyper_map = C.HyperMap()

    def construct(self, grads):
        """Clip grads by global norm construct"""
        global_norm_value = self.global_norm(grads)
        cond = P.GreaterEqual()(global_norm_value, self.clip_norm)
        global_norm = F.select(cond, global_norm_value, self.clip_norm)
        grads = self.hyper_map(F.partial(_apply_global_norm, self.clip_norm, global_norm), grads)
        return grads
