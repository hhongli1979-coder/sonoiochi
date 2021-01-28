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

import os
import numpy as np

import mindspore.ops.operations as P
from mindspore.nn import Cell
from mindspore.nn import ReLU
from mindspore.nn import Adam
from mindspore.nn import SoftmaxCrossEntropyWithLogits
from mindspore.nn import MultiFieldEmbeddingLookup
from mindspore import Tensor
from mindspore import context
from mindspore.common.parameter import Parameter
from mindspore.train import Model
from mindspore.train.callback import CheckpointConfig
from mindspore.train.callback import ModelCheckpoint
from mindspore.train.serialization import load_checkpoint
from mindspore.train.serialization import load_param_into_net
from mindspore.communication.management import init
from mindspore.communication.management import release
from mindspore.communication.management import get_rank
from mindspore.communication.management import get_group_size
from mindspore.parallel import set_algo_parameters
from mindspore.context import ParallelMode
from optimizer import FakeData
from optimizer import clean_all_ckpt_files
from optimizer import find_newest_ckpt_file
from optimizer import allclose_nparray


context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
class ParallelMultiFieldEmbeddingLookupNet(Cell):
    def __init__(self, vocab_size, embedding_size, field_size, param_init, target, slice_mode, sparse, operator, indices, field_ids):
        super().__init__()
        self.embedding = MultiFieldEmbeddingLookup(vocab_size=vocab_size,
            embedding_size=embedding_size, field_size=field_size,
            param_init=param_init, target=target, slice_mode=slice_mode,
            sparse=sparse, operator=operator)
        self.relu = ops.ReLU()
        self.indices = Tensor(indices)
        self.field_ids = Tensor(field_ids)
        if slice_mode == "table_column_slice":
            self.relu.shard((1, 1, 4), )
        elif slice_mode == "table_row_slice":
            self.relu.shard((4, 1, 1), )
        elif slice_mode == "batch_slice":
            self.relu.shard((4, 1, 1), )
	
    def construct(self, values, label):
        x = self.embedding(self.indices, values, self.field_ids)
        output = self.relu(x)
        return output


class ParallelMultiFieldEmbeddingLookupFactory:
    def __init__(self, vocab_size, embedding_size, field_size,
        param_init, target, slice_mode, sparse,
        operator, indices_shape, field_shape):
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.field_size = field_size
        self.param_init = param_init
        self.target = target
        self.slice_mode = slice_mode
        self.sparse = sparse
        self.operator = operator
        np.random.seed(1)
        self.indices = np.random.randint(0, 9, indices_shape, np.int32)
        self.field_ids = np.random.randint(0, 20, field_shape, np.int32)
        self.opt = None
        self.model = None
        self.standalone_ckpt = None
        self.parallel_ckpt = None
        self.loss_fn = None
		

    def _model_train_and_save_ckpt(self, net, dataset, epoch):
        self.opt = Adam(learning_rate=0.01, momentum=0.9, params=net.get_parameters())
        if self.target == 'CPU':
            self.opt.target = self.target
        if self.sparse:
            context.set_context(enable_sparse=True)
        self.model = Model(network=net,
                           loss_fn=self.loss_fn,
                           optimizer=self.opt)
        ckpt_config = CheckpointConfig(keep_checkpoint_max=1, save_checkpoint_steps=self.save_checkpoint_steps)
        ckpt_path = './rank_{}_ckpt'.format(self.global_rank_id)
        ckpt_callback = ModelCheckpoint(prefix='parallel', directory=ckpt_path,
                                        config=ckpt_config)
        clean_all_ckpt_files(ckpt_path)
        self.model.train(epoch=epoch,
                         train_dataset=dataset,
                         callbacks=[ckpt_callback],
                         dataset_sink_mode=False)
        newest_ckpt_file = find_newest_ckpt_file(ckpt_path)
        return load_checkpoint(newest_ckpt_file)
	
    def __mindspore_impl(self, parallel_mode, net, dataset, epoch, device_num=None, fully_use_devices=True, tensor_slice_align_enable=False, tensor_slice_align_size=16, elementwise_op_strategy_follow=False, full_batch=False, strategy_ckpt_save_file="./strategy_stage1.ckpt", strategy_ckpt_load_file="", eval_network=None, auto_parallel_search_mode='dynamic_programming'):
        set_algo_parameters(tensor_slice_align_enable=tensor_slice_align_enable, tensor_slice_align_size=tensor_slice_align_size, fully_use_devices=fully_use_devices, elementwise_op_strategy_follow=elementwise_op_strategy_follow)
        context.reset_auto_parallel_context()
        if device.num is None:
            context.set_auto_parallel_context(parallel_mode=parallel_mode, full_batch=full_batch, strategy_ckpt_save_file=strategy_ckpt_save_file, strategy_ckpt_load_file=strategy_ckpt_load_file, auto_parallel_search_mode=auto_parallel_search_mode)
        else:
            context.set_auto_parallel_context(parallel_mode=parallel_mode, device_num=device_num, full_batch=full_batch, strategy_ckpt_save_file=strategy_ckpt_save_file, strategy_ckpt_load_file=strategy_ckpt_load_file, auto_parallel_search_mode=auto_parallel_search_mode)
        ckpt_dict = self._model_train_and_save_ckpt(net=net, dataset=dataset, epoch=epoch, eval_network=eval_network)
        context.reset_auto_parallel_context()
		return ckpt
	
    def _mindspore_auto_parallel_impl(self, net, dataset, epoch, device_num, fully_use_devices=False, tensor_slice_align_enable=False, tensor_slice_align_size=16, elementwise_op_strategy_follow=False, full_batch=False, strategy_ckpt_save_file="./strategy_stage1.ckpt", strategy_ckpt_load_file="", eval_network=None, auto_parallel_search_mode='dynamic_programming'):
        return self.__mindspore_impl(parallel_mode=ParallelMode.AUTO_PARALLEL, net=net, dataset=dataset, epoch=epoch, device_num=device_num, tensor_slice_align_enable=tensor_slice_align_enable, tensor_slice_align_size=tensor_slice_align_size, fully_use_devices=fully_use_devices, elementwise_op_strategy_follow=elementwise_op_strategy_follow, full_batch=full_batch, strategy_ckpt_save_file=strategy_ckpt_save_file, strategy_ckpt_load_file=strategy_ckpt_load_file, eval_network=eval_network, auto_parallel_search_mode=auto_parallel_search_mode)

    def _mindspore_standalone_impl(self, net, dataset, epoch, full_batch=False, strategy_ckpt_save_file="", strategy_ckpt_load_file="", eval_network=None):
        return self.__mindspore_impl(parallel_mode=ParallelMode.STAND_ALONE, net=net, dataset=dataset, epoch=epoch, full_batch=full_batch, strategy_ckpt_save_file=strategy_ckpt_save_file, strategy_ckpt_load_file=strategy_ckpt_load_file, eval_network=eval_network)


    def mindspore_auto_parallel_impl(self, dataset, epoch, device_num):
        context.set_auto_parallel_context(parallel_mode=ParallelMode.AUTO_PARALLEL,
                                          device_num=device_num)
        parallel_mode_net = MultiFieldEmbeddingLookupNet(vocab_size=self.vocab_size,
            embedding_size=self.embedding_size, field_size=self.field_size,
            param_init=self.param_init, target=self.target, slice_mode=self.slice_mode,
            sparse=self.sparse, operator=self.operator,
            indices=self.indices, field_ids=self.field_ids)
        self.parallel_ckpt = self._mindspore_auto_parallel_impl(net=parallel_mode_net,
			epoch=epoch, dataset=dataset)

    def mindspore_standalone_impl(self, epoch, dataset):
        context.set_auto_parallel_context(parallel_mode=ParallelMode.STAND_ALONE)
        stand_alone_net = MultiFieldEmbeddingLookupNet(vocab_size=self.vocab_size,
            embedding_size=self.embedding_size, field_size=self.field_size,
            param_init=self.param_init, target=self.target, slice_mode=self.slice_mode,
            sparse=self.sparse, operator=self.operator, 
            indices=self.indices, field_ids=self.field_ids)
        self.standalone_ckpt = self._mindspore_standalone_impl(net=stand_alone_net,
            epoch=epoch, dataset=dataset)

    def checkpoint_cmp(self, inputs_np, label):
        standalone_net = ParallelMultiFieldEmbeddingLookupNet(vocab_size=self.vocab_size,
            embedding_size=self.embedding_size, field_size=self.field_size,
            param_init=self.param_init, target=self.target, slice_mode=self.slice_mode,
            sparse=self.sparse, operator=self.operator,
            indices=self.indices, field_ids=self.field_ids)
        parallel_net = ParallelMultiFieldEmbeddingLookupNet(vocab_size=self.vocab_size,
            embedding_size=self.embedding_size, field_size=self.field_size,
            param_init=self.param_init, target=self.target, slice_mode=self.slice_mode,
            sparse=self.sparse, operator=self.operator,
            indices=self.indices, field_ids=self.field_ids)
        load_param_into_net(standalone_net, self.standalone_ckpt)
        load_param_into_net(parallel_net, self.parallel_ckpt)
        standalone_out = standalone_net(Tensor(input_np), Tensor(label))
        parallel_out = parallel_net(Tensor(inputs_np), Tensor(label))
        allclose_nparray(standalone_out.asnumpy(), parallel_out.asnumpy(), 0.001, 0.001)

def test_auto_parallel_multifieldembeddinglookup_device_table_column_slice_mean():
    inputs_np = 10 * np.random.randn(64, 64).astype(np.float32)
    label = 10 * np.randon.randn(64, 64).astype(np.float32)
    fact = ParallelMultiFieldEmbeddingLookupFactory(target='DEVICE',
        slice_mode='table_column_slice', sparse=False, operator='MEAN')

    #stand alone
    standalone_dataset = FakeData(size=64, batch_size=64, image_size=(64, ))
    fact.mindspore_standalone_impl(dataset=standalone_dataset, epoch=2)

    #auto parallel
    parallel_dataset = FakeData(size=64, batch_size=8, image_size(64, ), use_parallel=True)
    fact.mindspore_auto_parallel_impl(dataset=parallel_dataset, epoch=2, device_num=8)

    #compare
 	fact.checkpoint_cmp(inputs_np=inputs_np, label=label)
