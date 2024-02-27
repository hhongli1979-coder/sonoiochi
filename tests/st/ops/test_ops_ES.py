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
import mindspore as ms
import numpy as np
import mindspore.dataset as ds
from mindspore import Tensor, context
from mindspore import ops, nn
from mindspore.communication import init, release
from mindspore.ops.operations.manually_defined import (
    EmbeddingTableImport,
    EmbeddingTableExport,
    EmbeddingComputeVarImport,
    EmbeddingComputeVarExport,
)

init()

table_id = 5
embedding_dim = 1
value_total_len = 30
max_key_num = 2


# Init
class InitNet(nn.Cell):
    def __init__(self):
        super(InitNet, self).__init__()
        self.ps_num_tensor = Tensor(1, ms.int32)
        self.ps_ids_tensor = Tensor([0], ms.int32)
        self.table_id_tensor = Tensor(table_id, ms.int32)
        self.es_op1 = ops.auto_generate.init_partition_map
        self.es_op2 = ops.auto_generate.init_embedding_hashmap
        self.depend = ops.Depend()

    def construct(self):
        es_op1 = self.es_op1(
            self.ps_num_tensor,
            self.ps_ids_tensor,
            _embedding_dim=embedding_dim,
            _max_key_num=max_key_num,
            _ps_num=1,
        )
        z = self.depend(self.table_id_tensor, es_op1)
        es_op2 = self.es_op2(
            z,
            value_total_len=value_total_len,
            embedding_dim=embedding_dim,
            bucket_size=100,
            initializer_mode="random_uniform",
            seed=1024,
            seed2=1024,
            _table_id=table_id,
        )
        return es_op2


def init_es_net_func():
    init_net = InitNet()
    _ = init_net()


# FindAndInit
def embedding_table_find_and_init_forward_func(
    table_id, keys, max_grad_norm, parameter=None
):
    y = ops.auto_generate.embedding_table_find_and_init(
        table_id,
        keys,
        max_grad_norm,
        embedding_dim,
        value_total_len,
        _embedding_dim=embedding_dim,
        _max_key_num=max_key_num,
        parameter=parameter,
    )
    return y


class EmbeddingTableFindAndInit(nn.Cell):
    def __init__(self):
        super(EmbeddingTableFindAndInit, self).__init__()
        self.table_id = Tensor(table_id, ms.int32)
        self.max_grad_norm = Tensor([1.0], ms.float32)
        self.b = ms.Parameter(Tensor(0, ms.float32), name="b", requires_grad=True)

    def construct(self, keys, w, b):
        x = embedding_table_find_and_init_forward_func(
            self.table_id, keys, self.max_grad_norm, self.b
        )
        y = x * w + b
        return y


class EmbeddingTableFindAndInitBackward(nn.Cell):
    def __init__(self):
        super(EmbeddingTableFindAndInitBackward, self).__init__()
        self.table_id = Tensor(table_id, ms.int32)
        self.max_grad_norm = Tensor([1.0], ms.float32)
        self.b = ms.Parameter(Tensor(0, ms.float32), name="b", requires_grad=True)

    def construct(self, keys):
        grad_parameter = ops.grad(embedding_table_find_and_init_forward_func, (3,))(
            self.table_id, keys, self.max_grad_norm, self.b
        )
        return grad_parameter


def fake_remote_lookup_uniqued_forward_func(
    table_id, keys, actual_keys_num, unique_indices, key_count, max_grad_norm
):
    return ops.auto_generate.fake_remote_lookup_uniqued(
        table_id,
        keys,
        actual_keys_num,
        unique_indices,
        key_count,
        max_grad_norm,
        embedding_dim,
        value_total_len,
        _embedding_dim=embedding_dim,
        _max_key_num=max_key_num,
    )


class FakeRemoteLookupUniqued(nn.Cell):
    def __init__(self):
        super(FakeRemoteLookupUniqued, self).__init__()
        self.table_id = Tensor(table_id, ms.int32)
        self.max_grad_norm = Tensor([1.0], ms.float32)

    def construct(self, keys, actual_keys_num, unique_indices, keys_count, w, b):
        x = fake_remote_lookup_uniqued_forward_func(
            self.table_id,
            keys,
            actual_keys_num,
            unique_indices,
            keys_count,
            self.max_grad_norm,
        )
        y = x * w + b
        return y


class EmbeddingTableFind(nn.Cell):
    def __init__(self):
        super(EmbeddingTableFind, self).__init__()
        self.op = ops.auto_generate.embedding_table_find
        self.table_id = Tensor(table_id, ms.int32)

    def construct(self, keys, w, b):
        x = self.op(
            self.table_id, keys, embedding_dim, -1.0, embedding_dim, max_key_num
        )
        y = x * w + b
        return y


class EmbeddingTableExport(nn.Cell):
    def __init__(self):
        super(EmbeddingTableExport, self).__init__()
        self.op = EmbeddingTableExport(
            [
                embedding_dim,
            ],
            [
                value_total_len,
            ],
            table_name=[
                "example1",
            ],
            only_var_flag=True,
        )
        self.file_path = Tensor(np.array("./es_export_table"))
        self.ps_id_tensor = Tensor(0, ms.int32)
        self.table_id = Tensor([table_id], ms.int32)

    def construct(self):
        y = self.op(self.file_path, self.ps_id_tensor, self.table_id)
        return y


class EmbeddingComputeVarExport(nn.Cell):
    def __init__(self):
        super(EmbeddingComputeVarExport, self).__init__()
        self.embedding_table_export = EmbeddingTableExport(
            [
                embedding_dim,
            ],
            [
                value_total_len,
            ],
            table_name=[
                "example1",
            ],
        )
        self.embedding_compute_var_export = EmbeddingComputeVarExport(
            [
                "example1",
            ]
        )
        self.file_path = Tensor(np.array("./es_export_table"))
        self.ps_id_tensor = Tensor(0, ms.int32)
        self.table_id = Tensor([table_id], ms.int32)
        self.depend = ops.Depend()

    def construct(self):
        export_op1 = self.embedding_table_export(
            self.file_path, self.ps_id_tensor, self.table_id
        )
        z = self.depend(self.file_path, export_op1)
        export_op2 = self.embedding_compute_var_export(
            z, self.ps_id_tensor, self.table_id
        )
        return export_op2


class EmbeddingTableImport(nn.Cell):
    def __init__(self):
        super(EmbeddingTableImport, self).__init__()
        self.op = EmbeddingTableImport(
            [
                embedding_dim,
            ],
            [
                value_total_len,
            ],
            table_name=[
                "example1",
            ],
            only_var_flag=True,
        )
        self.file_path = Tensor(np.array("./es_export_table"))
        self.ps_id_tensor = Tensor(0, ms.int32)
        self.table_id = Tensor([table_id], ms.int32)

    def construct(self):
        y = self.op(self.file_path, self.ps_id_tensor, self.table_id)
        return y


class EmbeddingComputeVarImport(nn.Cell):
    def __init__(self):
        super(EmbeddingComputeVarImport, self).__init__()
        self.embedding_table_import = EmbeddingTableImport(
            [
                embedding_dim,
            ],
            [
                value_total_len,
            ],
            table_name=[
                "example1",
            ],
        )
        self.embedding_compute_var_import = EmbeddingComputeVarImport(
            [
                "example1",
            ]
        )
        self.file_path = Tensor(np.array("./es_export_table"))
        self.ps_id_tensor = Tensor(0, ms.int32)
        self.table_id = Tensor([table_id], ms.int32)
        self.depend = ops.Depend()

    def construct(self):
        export_op1 = self.embedding_table_import(
            self.file_path, self.ps_id_tensor, self.table_id
        )
        z = self.depend(self.file_path, export_op1)
        export_op2 = self.embedding_compute_var_import(
            z, self.ps_id_tensor, self.table_id
        )
        return export_op2


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.cast = ops.cast
        self.table_id = Tensor(table_id, ms.int32)
        self.max_grad_norm = Tensor([1.0], ms.float32)
        self.w = ms.Parameter(Tensor(2.5, ms.float32), name="w", requires_grad=True)
        self.b = ms.Parameter(Tensor(0, ms.float32), name="b", requires_grad=True)

    def construct(self, keys):
        b = self.cast(self.b, ms.int32)
        y = embedding_table_find_and_init_forward_func(
            self.table_id, keys, self.max_grad_norm, b
        )
        z = y * self.w
        return z


def source():
    nums = 100
    data = [np.ones((2,)) for i in range(nums)]
    label = [np.ones((2,)) for i in range(nums)]
    for i in range(nums):
        yield data[i].astype(np.int64), label[i].astype(np.int32)


dataloader = ds.GeneratorDataset(source, column_names=["key", "value"])


def train():
    context.set_context(
        mode=context.GRAPH_MODE,
        device_target="Ascend",
        save_graphs=True,
        save_graphs_path="./dump_ir",
    )
    init_es_net_func()

    net = Net()

    net_loss = nn.CrossEntropyLoss()
    net_opt = nn.SGD(net.trainable_params(), 1e-2)
    model = ms.train.Model(net, net_loss, net_opt)

    print("============ Start Training ===============")
    for key, value in dataloader:
        print(f"key.shape: {key.shape}")
        print(f"value.shape: {value.shape}")
    model.train(
        epoch=100,
        train_dataset=dataloader,
        callbacks=[ms.train.LossMonitor()],
        dataset_sink_mode=True,
    )


if __name__ == "__main__":
    # train()
    # context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    # init
    init_es_net_func()
    # find and init
    net = EmbeddingTableFindAndInit()
    keys = Tensor([1, 2], ms.int64)
    w = Tensor(1.0, ms.float32)
    b = Tensor(10.0, ms.float32)
    out = net(keys, w, b)
    print(f"TableFindAndInit forward_out = {out}")
    # find and init backward
    backward_net = EmbeddingTableFindAndInitBackward()
    grad_keys = backward_net(keys)
    # print(f"TableFindAndInit backward_dx = {grad_keys}")
    # # fake remote
    # actual_keys_num = Tensor([2], ms.int64)
    # unique_indices = Tensor([0, 1], ms.int32)
    # keys_count = Tensor([1, 1], ms.int64)
    # net = FakeRemoteLookupUniqued()
    # out = net(keys, actual_keys_num, unique_indices, keys_count, w, b)
    # print(f"FakeRemoteLookupUniqued forward_out = {out}")
    # # table export
    # net = EmbeddingTableExport()
    # _ = net()
    # # table computevar export
    # net = EmbeddingComputeVarExport()
    # _ = net()
    # # table import
    # net = EmbeddingTableImport()
    # _ = net()
    # # table computevar import
    # net = Net()
    # _ = net()
    # # find
    # net = EmbeddingTableFind()
    # out = net(keys, w, b)
    # print(f"TableFind forward_out = {out}")
    release()
