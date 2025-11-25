# Copyright 2024 Huawei Technologies Co., Ltd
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
""" Distributed data parallel wrapper. """
import logging
from contextlib import contextmanager
from collections import deque
from mindspore import mint, nn, ops, _no_grad, Parameter
from mindspore.common import dtype as mstype
from mindspore.common.api import _pynative_executor
from mindspore.common.initializer import Zero
from mindspore.communication import get_rank, get_group_size, GlobalComm
from mindspore.communication.comm_func import all_gather_into_tensor, reduce_scatter_tensor, all_reduce


__all__ = ['fully_shard', 'FullyShardDataParallel']
def fully_shard(net):
    # for subcell in net.cells():
    #     if isinstance(subcell, "TransformerBlock"):
    #         subcell = FullyShardDataParallel(subcell)
    return FullyShardDataParallel(net)

class FullyShardDataParallel(nn.Cell):
    def set_model_fw_bw_hook(self, network, data_parallel_group, zero_shard_grad_group, depth):
        ''' register fw bw hook for the zero3 params '''
        @_no_grad()
        def all_gather_param(cell, wait_buffer):
            if not hasattr(cell, 'sharded_weight'):
                cell.sharded_weight = Parameter(0.0)
            cell.sharded_weight.assign_value(cell.weight)
            comm_handle = all_gather_into_tensor(cell.sharded_weight, group=self.data_parallel_group, async_op=True)
            wait_buffer.append(comm_handle)

        @_no_grad()
        def bp_all_gather_param(cell, bp_wait_buffer):
            if cell.cell_id in bp_wait_buffer or (hasattr(cell.weight, 'gathered') and cell.weight.gathered == 1):
                return
            if not hasattr(cell, 'sharded_weight'):
                cell.sharded_weight = Parameter(0.0)
            cell.sharded_weight.assign_value(cell.weight)
            (param, comm_handle) = all_gather_into_tensor(cell.sharded_weight, group=self.data_parallel_group, async_op=True)
            param.name = cell.weight.name
            cell.weight.gathered = 1
            bp_wait_buffer[cell.cell_id] = (param, comm_handle, cell)

        @_no_grad()
        def reduce_scatter_grad(param, wait_grad_buffer):
            ''' reduce scatter for param grad after grad mean reduction '''
            # logging.warning("reduce scatter param grad for: %s", param.name)
            print("reduce scatter param grad for: ", param.name, flush=True)
            if self.grad_reduce_in_fp32:
                param.full_grad = ops.cast(param.full_grad, mstype.float32)

            if self.average_in_collective:
                param.full_grad = mint.div(param.full_grad, get_group_size(self.data_parallel_group))

            comm_handle = reduce_scatter_tensor(param.full_grad, group=self.data_parallel_group, async_op=True)
            wait_grad_buffer.append(comm_handle)

        @_no_grad()
        def all_reduce_grad(param):
            grad, _ = all_reduce(param.grad, group=self.zero_shard_grad_group, async_op=False)
            return grad

        def wait_grad(param, wait_grad_buffer):
            ''' wait for grad reduction, and do grad accumulation'''
            (grad, handle) = wait_grad_buffer.popleft()
            handle.wait()
            param.grad.copy_(mint.add(param.grad, grad))
            param.full_grad = None

        wait_buffer = deque()
        bp_wait_buffer = {}
        wait_grad_buffer = deque()
        self.data_parallel_group = data_parallel_group
        self.zero_shard_grad_group = zero_shard_grad_group
        self.z3_optim_cells = []

        # pylint: disable=W0622
        def _pre_forward_cell_hook(cell, input):
            # print("in the pre forward hook:", cell.weight.name, flush=True)
            # def hook_fn(grad):
                # print("triggered full grad:", cell.weight.name, flush=True)
                # cell.weight.full_grad = grad[0]
            # hook = ops.HookBackward(hook_fn)

            cell_id = cell.cell_id
            if cell._has_config_recompute and _pynative_executor.enable_grad():
                bp_all_gather_param(cell, bp_wait_buffer)
                if cell_id in bp_wait_buffer:
                    (full_param, handle, pre_cell) = bp_wait_buffer.pop(cell_id)
                    handle.wait()
                    pre_cell.weight.assign_value(full_param)

                next_cell_id = cell_id - self.layer_comm_op_size
                if next_cell_id >= 0:
                    next_cell = self.z3_optim_cells[next_cell_id]
                    bp_all_gather_param(next_cell, bp_wait_buffer)
                # cell.weight = hook(cell.weight)
                return input

            if hasattr(cell, 'zero_start'):
                all_gather_param(cell, wait_buffer)
            (full_param, handle) = wait_buffer.popleft()
            handle.wait()
            cell.weight.assign_value(full_param)

            next_cell_id = cell.next_cell_id
            if next_cell_id is not None:
                next_cell = self.z3_optim_cells[next_cell_id]
                all_gather_param(next_cell, wait_buffer)
            # cell.weight = hook(cell.weight)
            return input

        # pylint: disable=W0622, W0613
        def _post_forward_cell_hook(cell, input, output):
            print("in the post forward hook:", cell.weight.name, flush=True)
            if cell._has_config_recompute and _pynative_executor.enable_grad():
                return output
            cell.weight.assign_value(cell.sharded_weight)
            cell.weight.gathered = 2
            return output

        # pylint: disable=W0622, W0613
        def _pre_backward_cell_hook(cell, grad_output):
            print("in the pre backward hook:", cell.weight.name, flush=True)
            cell_id = cell.cell_id
            bp_all_gather_param(cell, bp_wait_buffer)
            if cell_id in bp_wait_buffer:
                (full_param, handle, post_cell) = bp_wait_buffer.pop(cell_id)
                handle.wait()
                post_cell.weight.assign_value(full_param)


            pre_cell_id = cell.cell_id - self.layer_comm_op_size
            if pre_cell_id > 0:
                pre_cell = self.z3_optim_cells[pre_cell_id]
                bp_all_gather_param(pre_cell, bp_wait_buffer)

        # pylint: disable=W0622, W0613
        def _post_backward_cell_hook(cell, grad_input, grad_output):
            print("in the post backward hook:", cell.weight.name, flush=True)
            cell.weight.assign_value(cell.sharded_weight)
            cell.weight.gathered = 3
            reduce_scatter_grad(cell.weight, wait_grad_buffer)
            next_cell_id = cell.next_cell_id
            if next_cell_id is not None:
                next_cell = self.z3_optim_cells[next_cell_id]
                wait_grad(next_cell.weight, wait_grad_buffer)
                if self.zero_shard_grad_group is not None:
                    next_cell_grad = all_reduce_grad(next_cell.weight)
                    next_cell.weight.grad.copy_(next_cell_grad)
            if hasattr(cell, 'zero_start'):
                wait_grad(cell.weight, wait_grad_buffer)
                if self.zero_shard_grad_group is not None:
                    cell_grad = all_reduce_grad(cell.weight)
                    cell.weight.grad.copy_(cell_grad)

        def recursion_cells(cell):
            sub_cells_list = cell.cells()
            for sub_cell in sub_cells_list:
                if sub_cell.__class__.__name__ in ["Dense"] and sub_cell.weight.requires_grad: # and sub_cell.use_zero3:
                    sub_cell.pre_cell_id = sub_cell.next_cell_id = None
                    self.z3_optim_cells.append(sub_cell)
                else:
                    recursion_cells(sub_cell)

        recursion_cells(network)
        comm_op_nums = len(self.z3_optim_cells)
        layer_nums = depth if depth else comm_op_nums
        self.layer_comm_op_size = 1
        if layer_nums > 0:
            self.layer_comm_op_size = comm_op_nums // layer_nums
        print("sharded self.z3_optim_cells: ", self.z3_optim_cells, flush=True)

        if self.z3_optim_cells:
            self.z3_optim_cells[0].zero_start = True
            self.z3_optim_cells[-1].zero_end = True

        for i in range(len(self.z3_optim_cells) - 1):
            self.z3_optim_cells[i].cell_id = i
            self.z3_optim_cells[i].next_cell_id = i + 1
            self.z3_optim_cells[i + 1].pre_cell_id = i
        if self.z3_optim_cells:
            self.z3_optim_cells[len(self.z3_optim_cells) - 1].cell_id = len(self.z3_optim_cells) - 1


        for i, sub_cell in enumerate(self.z3_optim_cells):
            sub_cell.register_forward_pre_hook(_pre_forward_cell_hook)
            sub_cell.register_forward_hook(_post_forward_cell_hook)
            sub_cell.register_backward_pre_hook(_pre_backward_cell_hook)
            sub_cell.register_backward_hook(_post_backward_cell_hook)

    def shard_param(self, module, group):
        for subcell in self.z3_optim_cells:
            param = subcell.weight
            shard_size = get_group_size(group)
            shard_id = get_rank(group)
            if len(param.shape) > 1:
                if param.shape[0] % shard_size == 0: # what if individable; exclude bias and norm
                    param.assign_value(ops.split(param, param.shape[0] // shard_size, axis=0)[shard_id])
                    param.zero3 = True
                    grad_dtype = mstype.float32 if self.grad_reduce_in_fp32 else param.dtype
                    param.main_grad = None
                    param.grad = ops.Tensor(shape=param.shape, dtype=grad_dtype, init=Zero())
                    self.zero3_param.append(param)

    def __init__(
            self,
            module,
            data_parallel_group=GlobalComm.WORLD_COMM_GROUP,
            zero_shard_grad_group=None,
            average_in_collective=True,
        ):
        super(FullyShardDataParallel, self).__init__(auto_prefix=False)
        self.module = module
        self.param_to_buffer = {}
        self.zero3_param = []
        self.depth = None
        
        self.grad_reduce_in_fp32 = True
        self.average_in_collective = average_in_collective
        self.set_model_fw_bw_hook(self.module, data_parallel_group, zero_shard_grad_group, self.depth)
        self.shard_param(self.module, data_parallel_group)
        self._register_hook_for_params()

    def set_input_tensor(self, input_tensor):
        """ set input tensor for model"""
        self.module.set_input_tensor(input_tensor)

    def construct(self, *inputs, **inputs_dict):
        """ construct for DistributedDataParallel. """
        output = self.module(*inputs, **inputs_dict)
        return output

    def zero_grad(self):
        """ reset buffers for the next train iteration. """
        for param in self.zero3_param:
            param.grad.zero_()

    def _register_hook_for_params(self):
        """ register backward hook for each params. """
        for param in self.zero3_param:
            print("register param hook for param", param.name, flush=True)
            param.register_hook(self._make_param_hook(param))

    def _make_param_hook(
            self,
            param
        ):
        """ make closure function as the param hook. """
        def param_hook(grad):
            # logging.warning("in param hook for: %s", param.name)
            print("in param hook for: ", param.name, flush=True)
            param.full_grad = grad
            return param.grad

        return param_hook
