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
import pytest
import numpy as np
import os
import shutil
 
import mindspore as ms
import mindspore.nn as nn
from mindspore import context, Tensor, Parameter, Symbol
from mindspore.ops import operations as P
from mindspore.parallel.shard import Layout
from mindspore.common.api import _cell_graph_executor
from mindspore.nn import Cell, TrainOneStepCell, Momentum, WithLossCell
from parallel.utils.utils import ParallelValidator
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
from mindspore.train import Model
from tests.dataset_mock import MindData
 
 
# remove ir graph
def remove_files(graph_path=None):
    if os.path.exists(graph_path):
        shutil.rmtree(graph_path, ignore_errors=True)
 
 
# test_gradient_mean
def test_layout_redistribution_gradient_mean():
    """
    Feature: config layout for dynamic shape
    Description: no redistribution
    Expectation: compile success
    """
    graph_path = './test_context/test_gradient_mean_graphs'
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    class DynamicMulNet(Cell):
        def __init__(self, strategy1):
            super().__init__()
            self.mul = P.Mul().shard(strategy1)
            layout = Layout((8, 1, 1), ("dp", "mp", "xp"))
            layout1 = (layout("None", "None", "None"),)
 
            self.gelu = P.GeLU().shard(layout1)
            self.w = Parameter(Tensor(np.ones([8]), dtype=ms.float32), "w2")
 
        def construct(self, x, y):
            out = self.mul(x, self.w)
            out = self.gelu(out)
            return out
 
    strategy1 = ((8, 1, 1), (1,))
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0,
                                      gradients_mean=True, full_batch=True)
    net = DynamicMulNet(strategy1)
 
    x = Tensor(shape=[16, None, 8], dtype=ms.float32)
    y = Tensor(shape=[None, None, None], dtype=ms.float32)
    net.set_inputs(x, y)
 
    # compile
    optimizer = Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    train_net = TrainOneStepCell(net, optimizer)
    train_net.set_train()
    train_net.set_inputs(x, y)
    phase, _ = _cell_graph_executor.compile(train_net, x, y)
    context.reset_auto_parallel_context()
 
    # validate
    validator = ParallelValidator(net, phase)
    assert validator.check_node_inputs_has('_VirtualDiv-0', ['AllGather-0'])
    assert validator.check_node_attrs('_MirrorOperator-0', {'mean_flag': True})
 
 
# test_enable_alltoall
def test_layout_extend_moe_enable_alltoall():
    """
    Feature: test layout extend
    Description: dev_num is 16, modify MOE.
    Expectation: compile success
    """
    from mindspore.ops import composite as C
    from tests.ut.python.ops.test_math_ops import VirtualLoss
 
    grad_all = C.GradOperation(get_all=True)
 
    class GradWrap(nn.Cell):
        def __init__(self, network):
            super(GradWrap, self).__init__()
            self.network = network
 
        def construct(self, y):
            return grad_all(self.network)(y)
 
    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network
 
        def construct(self, y):
            predict = self.network(y)
            return self.loss(predict)
 
    class Net3(nn.Cell):
        def __init__(self, weight, in_layout1, in_layout2):
            super().__init__()
            self.matmul1 = P.BatchMatMul().shard(in_strategy=in_layout2)
            self.gelu = P.GeLU().shard(in_strategy=in_layout1)
            self.w = Parameter(weight, "w1")
 
        def construct(self, y):
            out1 = self.gelu(y)
            out1 = self.matmul1(out1, self.w)
            return out1
 
    graph_path = './test_context/test_enable_alltoall_graphs'
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", dataset_strategy="full_batch",
                                      device_num=16, global_rank=0, enable_alltoall=True)
    layout = Layout((2, 2, 4), ("vp", "dp", "mp"))
    layout1 = (layout("None", ("dp", "vp"), "None"),)
    layout2 = (layout(("dp", "vp"), "None", "None"), layout(("dp", "vp"), "None", "mp"))
    x1 = Tensor(np.ones([8, 1024, 1024]), dtype=ms.float32)
    w1 = Tensor(np.ones([8, 1024, 1024]), dtype=ms.float32)
    net = GradWrap(NetWithLoss(Net3(w1, layout1, layout2)))
 
    # compile
    net.set_auto_parallel()
    net.set_train()
    phase, _ = _cell_graph_executor.compile(net, x1)
    context.reset_auto_parallel_context()
 
    # validation
    validator = ParallelValidator(net, phase)
    assert validator.check_parameter_shape('network.network.w', [2, 1024, 256])
    assert validator.check_node_attrs('AlltoAll-0', {'comm_reuse': True})
 
 
# test_comm_fusion
class Net(nn.Cell):
    """Net definition"""
 
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Dense(128, 768, activation='relu')
        self.fc2 = nn.Dense(128, 768, activation='relu')
        self.fc3 = nn.Dense(128, 768, activation='relu')
        self.fc4 = nn.Dense(768, 768, activation='relu')
        self.relu4 = nn.ReLU()
        self.relu5 = nn.ReLU()
        self.transpose = P.Transpose()
        self.matmul1 = P.MatMul()
        self.matmul2 = P.MatMul()
 
    def construct(self, x):
        q = self.fc1(x)
        k = self.fc2(x)
        v = self.fc3(x)
        k = self.transpose(k, (1, 0))
        c = self.relu4(self.matmul1(q, k))
        s = self.relu5(self.matmul2(c, v))
        s = self.fc4(s)
        return s
 
 
class Dataset(MindData):
    def __init__(self, predict, label, length=3):
        super(Dataset, self).__init__(size=length)
        self.predict = predict
        self.label = label
        self.index = 0
        self.length = length
 
    def __iter__(self):
        return self
 
    def __next__(self):
        if self.index >= self.length:
            raise StopIteration
        self.index += 1
        return self.predict, self.label
 
    def reset(self):
        self.index = 0
 
 
class DenseNet1(nn.Cell):
    def __init__(self, has_bias=True, activation='relu'):
        super(DenseNet1, self).__init__()
        self.fc1 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc2 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc3 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc4 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
 
    def construct(self, x):
        q = self.fc1(x)
        k = self.fc2(q)
        v = self.fc3(k)
        s = self.fc4(v)
        return s
 
 
class DenseNet2(nn.Cell):
    def __init__(self, has_bias=True, activation='relu'):
        super(DenseNet2, self).__init__()
        self.fc1 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc2 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc3 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc4 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc5 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc6 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc7 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
        self.fc8 = nn.Dense(128, 128, has_bias=has_bias, activation=activation)
 
    def construct(self, x):
        q = self.fc1(x)
        k = self.fc2(q)
        v = self.fc3(k)
        s = self.fc4(v)
        t = self.fc5(s)
        u = self.fc6(t)
        w = self.fc7(u)
        z = self.fc8(w)
        return z
 
 
class SimpleDMLNet(nn.Cell):
    def __init__(self, net1, net2):
        super(SimpleDMLNet, self).__init__()
        self.backbone1 = net1
        self.backbone2 = net2
 
    def construct(self, x):
        x1 = self.backbone1(x)
        x2 = self.backbone2(x)
        return x1 + x2
 
 
def train_common(net):
    device_num = 4
    context.set_auto_parallel_context(device_num=device_num, parameter_broadcast=False)
    context.set_context(mode=context.GRAPH_MODE)
 
    batch_size = 32
    predict = Tensor(np.ones([batch_size, 128]), dtype=ms.float32)
    label = Tensor(np.ones([batch_size]), dtype=ms.int32)
    dataset = Dataset(predict, label, 2)
 
    loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    opt = Momentum(net.trainable_params(), learning_rate=0.01, momentum=0.9)
    model = Model(net, loss, opt)
 
    model.train(epoch=2, train_dataset=dataset, dataset_sink_mode=False)
    allreduce_fusion_dict = _cell_graph_executor._get_allreduce_fusion(model._train_network)
    print(allreduce_fusion_dict)
    return allreduce_fusion_dict
 
 
# Get the file path of the .ir with the largest file size whose file name contains keyword
def find_ir_file_path(graph_path, file_name_keyword):
    largest_size = 0
    ir_graph_name = None
 
    for root, _, files in os.walk(graph_path):
        for file in files:
            if file.endswith('.ir') and file_name_keyword in file:
                file_path = os.path.join(root, file)
                file_size = os.path.getsize(file_path)
 
                if file_size > largest_size:
                    largest_size = file_size
                    ir_graph_name = file
    print(f"file path is {os.path.join(root, ir_graph_name)}")
    return os.path.join(root, ir_graph_name)
 
 
# check the number of attrs of nodes in the graph file
def check_node_attrs_pair(file_path, check_pairs):
    import subprocess
    # check_pairs = {'node_name': {'key_word1': '1', 'key_word2': '2'}}
    if check_pairs is None:
        raise ValueError("check_pairs is None")
    for node_name, sub_dict in check_pairs.items():
        for key_word, expected_value in sub_dict.items():
            grep_command = f"grep '{node_name}' {file_path} | grep '{key_word}'"
            grep_output = subprocess.check_output(grep_command, shell=True)
            if not grep_output:
                raise ValueError(f"Failed to find {node_name} in {file_path}")
            split_grep_output = str(grep_output, 'utf-8').strip().split("\n")
            appear_count = len(split_grep_output)
            assert appear_count == expected_value, f"The pattern {sub_dict} appears {appear_count}, expect {expected_value}"
 
 
def test_allreduce_fusion_auto():
    """
    Feature: test_allreduce_fusion in auto mode
    Description: allreduce fusion in auto mode
    Expectation: success
    """
    graph_path = './test_context/test_allreduce_fusion_auto_graphs'
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    comm_fusion_dict = {"allreduce": {"mode": "auto", "config": None}}
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", comm_fusion=comm_fusion_dict)
    net = SimpleDMLNet(DenseNet1(has_bias=False, activation=None), DenseNet2(has_bias=False, activation=None))
    allreduce_fusion_dict = train_common(net)
    expect_dict = {'backbone2.fc8.weight': 1,
                   'backbone2.fc7.weight': 1,
                   'backbone2.fc6.weight': 1,
                   'backbone1.fc4.weight': 1,
                   'backbone1.fc3.weight': 1,
                   'backbone1.fc2.weight': 1,
                   'backbone2.fc5.weight': 1,
                   'backbone2.fc4.weight': 1,
                   'backbone2.fc3.weight': 1,
                   'backbone2.fc2.weight': 1,
                   'backbone2.fc1.weight': 1,
                   'backbone1.fc1.weight': 1}
    assert allreduce_fusion_dict == expect_dict
 
 
def test_allreduce_fusion_size():
    """
    Feature: test_allreduce_fusion in size mode
    Description: allreduce fusion in size mode
    Expectation: success
    """
    from mindspore.parallel import _cost_model_context as cost_model_context
    graph_path = './test_context/test_allreduce_fusion_size_graphs'
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    comm_fusion_dict = {"allreduce": {"mode": "size", "config": 32}}
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", comm_fusion=comm_fusion_dict)
    net = SimpleDMLNet(DenseNet1(has_bias=False, activation=None), DenseNet2(has_bias=False, activation=None))
    allreduce_fusion_dict = train_common(net)
    expect_dict = {'backbone2.fc8.weight': 1,
                   'backbone2.fc7.weight': 1,
                   'backbone2.fc6.weight': 1,
                   'backbone1.fc4.weight': 1,
                   'backbone1.fc3.weight': 1,
                   'backbone1.fc2.weight': 1,
                   'backbone2.fc5.weight': 1,
                   'backbone2.fc4.weight': 1,
                   'backbone2.fc3.weight': 1,
                   'backbone2.fc2.weight': 1,
                   'backbone2.fc1.weight': 1,
                   'backbone1.fc1.weight': 1}
    assert allreduce_fusion_dict == expect_dict
    cost_model_context.reset_cost_model_context()
 
 
def test_lamb_split_fusion_in_index():
    """
    Feature: test_allreduce_fusion in index mode
    Description: allreduce fusion in index mode
    Expectation: success
    """
    from mindspore.nn.optim import Lamb
 
    graph_path = './test_context/test_lamb_split_fusion_in_index_graphs'
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    comm_fusion_dict = {"allreduce": {"mode": "index", "config": [2, 4, 6, 8]}}
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=2, enable_parallel_optimizer=True,
                                      comm_fusion=comm_fusion_dict, dataset_strategy="data_parallel")
    inputs = Tensor(np.ones([32, 128]).astype(np.float32))
    label = Tensor(np.zeros([32, 768]).astype(np.float32))
 
    # train
    net = Net()
    net.set_train()
    loss = nn.SoftmaxCrossEntropyWithLogits()
    optimizer = Lamb(net.trainable_params(), learning_rate=0.1)
 
    net_with_loss = WithLossCell(net, loss)
    train_network = TrainOneStepCell(net_with_loss, optimizer)
    _cell_graph_executor.compile(train_network, inputs, label)
 
    # validation
    validate_ir = find_ir_file_path(graph_path, "validate")
    # check_pairs = {
    #     "AllReduce": {"fusion: I64(1024)": 3, "fusion: I64(1025)": 2, "fusion: I64(1026)": 2, "fusion: I64(1027)": 1}}
    check_pairs = {"AllReduce": {"fusion: I64(1)": 4}}
    check_node_attrs_pair(validate_ir, check_pairs)
    context.reset_auto_parallel_context()
 
 
# test_force_fp32_comm
def test_force_fp32_comm():
    """
    Feature: test output strategy for matmul operator
    Description: transpose_b is false, set output strategy and use reduce scatter
    Expectation: compile success
    """
    import subprocess
    from mindspore.ops import composite as C
    from mindspore.parallel._auto_parallel_context import auto_parallel_context
    from tests.ut.python.ops.test_math_ops import VirtualLoss
 
    grad_all = C.GradOperation(get_all=True)
 
    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network
 
        def construct(self, x, y, b):
            predict = self.network(x, y, b)
            return self.loss(predict)
 
    class GradWrap(nn.Cell):
        def __init__(self, network):
            super(GradWrap, self).__init__()
            self.network = network
 
        def construct(self, x, y, b):
            return grad_all(self.network)(x, y, b)
 
    class Net(nn.Cell):
        def __init__(self, matmul_in_strategy, matmul_out_strategy, mul_strategy):
            super().__init__()
            self.matmul = P.MatMul().shard(matmul_in_strategy, matmul_out_strategy)
            self.mul = P.Mul().shard(mul_strategy)
 
        def construct(self, x, y, b):
            out = self.matmul(x, y)
            out = self.mul(out, b)
            return out
 
    # save graph
    graph_path = './test_context/test_force_fp32_comm_graph'
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    assert not auto_parallel_context().get_force_fp32_communication()
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0,
                                      force_fp32_communication=True, dataset_strategy="full_batch")
    assert auto_parallel_context().get_force_fp32_communication()
    matmul_in_strategy = ((2, 2), (2, 2))
    matmul_out_strategy = ((4, 2),)
    mul_strategy = ((4, 2), (4, 2))
    net = GradWrap(NetWithLoss(Net(matmul_in_strategy, matmul_out_strategy, mul_strategy)))
 
    x = Tensor(np.ones([128, 32]), dtype=ms.float16)
    y = Tensor(np.ones([32, 64]), dtype=ms.float16)
    b = Tensor(np.ones([128, 64]), dtype=ms.float16)
 
    if os.path.exists(graph_path):
        shutil.rmtree(graph_path, ignore_errors=True)
 
    # compile_net(net, x, y, b)
    net.set_train()
    _cell_graph_executor.compile(net, x, y, b)
 
    # file = "./rank_0/*validate*.ir"
    file = find_ir_file_path(graph_path, "validate")
    para = "PrimFunc_Cast"
    output = subprocess.check_output(
        ["grep -r '%s' %s | wc -l" % (para, file)],
        shell=True)
    out = str(output, 'utf-8').strip()
    assert out == "2"
    context.reset_auto_parallel_context()
    assert not auto_parallel_context().get_force_fp32_communication()
 
 
def test_convolution_data_parallel_loss_repeated_mean():
    """
    Feature: test convolution data parallel
    Description: shard n dimension
    Expectation: compile success
    """
    from mindspore.ops._primitive_cache import _get_cache_prim
    from mindspore.ops.auto_generate.gen_ops_prim import Convolution
 
    class Net(Cell):
        def __init__(self, conv2d_weight, out_channel, kernel_size, pad_mode, stride, dilation=1, group=1, pad=0,
                     strategy1=None, strategy2=None):
            super().__init__()
            self.conv2d = _get_cache_prim(Convolution)().shard(strategy1)
            self.neg = P.Neg().shard(strategy2)
            self.conv2d_weight = Parameter(conv2d_weight, "w1")
            self.stride = stride
            self.pad = pad
            self.dilation = dilation
            self.group = group
 
        def construct(self, x, b):
            out = self.conv2d(x, self.conv2d_weight, None, self.stride, self.pad, self.dilation, False, (0, 0),
                              self.group)
            out = self.neg(out)
            return out
 
    graph_path = './test_context/test_loss_repeated_mean_graph'
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    _x = Tensor(np.ones([32, 16, 8, 8]), dtype=ms.float32)
    _b = Tensor(np.ones([32, 16, 8, 8]), dtype=ms.float32)
    _w1 = Tensor(np.ones([8, 16, 2, 2]), dtype=ms.float32)
 
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", dataset_strategy="full_batch", device_num=8,
                                      global_rank=0,
                                      loss_repeated_mean=True)
    strategy1 = ((4, 1, 1, 1), (1, 1, 1, 1))
    strategy2 = ((4, 1, 1, 1),)
    net = Net(_w1, out_channel=8, kernel_size=2, pad_mode="same", stride=1, strategy1=strategy1, strategy2=strategy2)
 
    # phase = compile_net(net)
    optimizer = Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    train_net = TrainOneStepCell(net, optimizer)
    train_net.set_train()
    phase, _ = _cell_graph_executor.compile(train_net, _x, _b)
    context.reset_auto_parallel_context()
 
    validator = ParallelValidator(net, phase)
    sub_graph = {
        '_VirtualDiv-0': ['Convolution-0'],
        'Neg-0': ['_VirtualDiv-0']
    }
    assert validator.check_graph_structure(sub_graph)
 
 
# test group_ckpt_save_file
def test_six_matmul_save_group_ckpt_save_file():
    import numpy as np
    import mindspore as ms
    import mindspore.nn as nn
    from mindspore import Tensor, Parameter
    from mindspore import context
    from mindspore.common.api import _cell_graph_executor
    from mindspore.context import set_auto_parallel_context, reset_auto_parallel_context
    from mindspore.ops import composite as C
    from mindspore.ops import operations as P
    from tests.ut.python.ops.test_math_ops import VirtualLoss
 
    grad_all = C.GradOperation(get_all=True)
 
    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network
 
        def construct(self, x1, x6):
            predict = self.network(x1, x6)
            return self.loss(predict)
 
    class GradWrap(nn.Cell):
        def __init__(self, network):
            super(GradWrap, self).__init__()
            self.network = network
 
        def construct(self, x1, x6):
            return grad_all(self.network)(x1, x6)
 
    class Net(nn.Cell):
        def __init__(self, strategy1, strategy2, strategy3, strategy4, strategy5, strategy6):
            super().__init__()
            self.matmul1 = P.MatMul().shard(strategy1)
            self.matmul2 = P.MatMul().shard(strategy2)
            self.matmul3 = P.MatMul().shard(strategy3)
            self.matmul4 = P.MatMul().shard(strategy4)
            self.matmul5 = P.MatMul().shard(strategy5)
            self.matmul6 = P.MatMul().shard(strategy6)
            self.weight1 = Parameter(Tensor(np.ones([32, 64]), dtype=ms.float32), name="weight1")
            self.weight2 = Parameter(Tensor(np.ones([64, 64]), dtype=ms.float32), name="weight2")
            self.weight3 = Parameter(Tensor(np.ones([64, 128]), dtype=ms.float32), name="weight3")
            self.weight4 = Parameter(Tensor(np.ones([128, 64]), dtype=ms.float32), name="weight4")
            self.weight5 = Parameter(Tensor(np.ones([64, 128]), dtype=ms.float32), name="weight5")
            self.weight6 = Parameter(Tensor(np.ones([32, 128]), dtype=ms.float32), name="weight6")
 
        def construct(self, x1, x6):
            out = self.matmul1(x1, self.weight1)
            out = self.matmul2(out, self.weight2)
            out = self.matmul3(out, self.weight3)
            out = self.matmul4(out, self.weight4)
            out = self.matmul5(out, self.weight5)
            out = out + self.weight6
            out = self.matmul6(out, x6)
            return out
 
    reset_auto_parallel_context()
    file_path = "./test_context/test_group_ckpt_save_file/"
    group_ckpt_save_file = f"{file_path}/group_stage1.ckpt"
    set_auto_parallel_context(device_num=8, global_rank=0,
                              strategy_ckpt_config={"save_file": f"{file_path}/strategy_stage1.ckpt"},
                              group_ckpt_save_file=group_ckpt_save_file, dataset_strategy="full_batch")
    remove_files(file_path)
    strategy1 = ((8, 1), (1, 1))
    strategy2 = ((1, 8), (8, 1))
    strategy3 = ((2, 2), (2, 2))
    strategy4 = ((1, 1), (1, 8))
    strategy5 = ((4, 2), (2, 1))
    strategy6 = ((4, 1), (1, 2))
    net = GradWrap(NetWithLoss(Net(strategy1, strategy2, strategy3, strategy4, strategy5, strategy6)))
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel")
    x1 = Tensor(np.ones([32, 32]), dtype=ms.float32)
    x6 = Tensor(np.ones([128, 32]), dtype=ms.float32)
    net.set_train()
    _cell_graph_executor.compile(net, x1, x6)
    assert os.path.exists(group_ckpt_save_file) and os.path.isfile(
        group_ckpt_save_file), f"The group_ckpt_save_file {group_ckpt_save_file} is not exit"
 
 
def check_node_dependency_backward_search(file_path, backward_lines, dependency_list):
    import subprocess
    import re
    # dependency_list = [start_unique_node, use_node_idx, use_node_idx, ..., end_node_name]
    start_node = dependency_list.pop(0)
    # Matching lines and their preceding backward_lines lines will be output.
    matched_start_lines = subprocess.check_output(
        [f"grep '{start_node}' {file_path} -B {backward_lines}"],
        shell=True)
    if not matched_start_lines:
        raise ValueError(f"Failed to find {start_node} in {file_path}")
    split_matched_start_lines = str(matched_start_lines, 'utf-8').strip().split("\n")
 
    find_node_mark = re.findall(r"%\d+", split_matched_start_lines[-1])[0]
    for line in reversed(split_matched_start_lines):
        # find all %n mark in current node, remove the first one (self)
        current_node_mark = re.findall(r"%\d+", line)
        if not current_node_mark:
            continue
        # match the first %n mark in current node, continue to search its use_node
        if find_node_mark == current_node_mark[0]:
            all_use_node_mark = current_node_mark[1:] # all_use_node_mark===['%16']
            use_idx = dependency_list.pop(0) # PrimFunc_Cast
            # The last value of dependency_list is the end node name
            if not dependency_list:
                # if the end node name is not in the last line, return False
                assert use_idx in line, f"Failed to find {use_idx} in {line}"
                break
            else:
                # find use node mark
                if use_idx >= len(all_use_node_mark):
                    raise ValueError(f"{use_idx} is out of range, all_use_node_mark is {all_use_node_mark}")
                find_node_mark = all_use_node_mark[use_idx]
        else:
            continue
    if dependency_list:
        raise ValueError(f"Failed to find all dependency nodes in {file_path}")
 
 
# test gradient_fp32_sync=True
def test_gradient_fp32_sync_true():
    import re
    import numpy as np
 
    import mindspore as msm
    import mindspore.nn as nn
    from mindspore import Tensor
    from mindspore import context
    from mindspore.common.api import _cell_graph_executor
    from mindspore.ops import composite as C
    from mindspore.ops import operations as P
    from mindspore.ops.operations.math_ops import BesselJ0, BesselJ1, BesselI0, BesselI1
    from tests.ut.python.ops.test_math_ops import VirtualLoss
 
    grad_all = C.GradOperation(get_all=True)
 
    class Net(nn.Cell):
        def __init__(self, strategy1):
            super().__init__()
            self.matmul = P.MatMul().shard(strategy1)
            self.cast = P.Cast()
            from mindspore import Tensor, Parameter
            self.y = Parameter(Tensor(np.ones([32, 64]), dtype=ms.float16))
            self.b = Parameter(Tensor(np.ones([64, 64]), dtype=ms.float32))
 
        def construct(self, x, y, b):
            out = self.matmul(x, self.y)
            b = self.cast(self.b, ms.float16)
            out = self.matmul(out, b)
            return out
        
    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network
 
        def construct(self, x, y, b):
            predict = self.network(x, y, b)
            return self.loss(predict)
 
    class GradWrap(nn.Cell):
        def __init__(self, network):
            super(GradWrap, self).__init__()
            self.network = network
 
        def construct(self, x, y, b):
            return grad_all(self.network)(x, y, b)
 
    graph_path = "./test_context/test_gradient_fp32_sync_graphs"
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    context.set_auto_parallel_context(device_num=8, global_rank=0, gradient_fp32_sync=True)
    strategy1 = ((2, 2), (2, 2))
    net = GradWrap(NetWithLoss(Net(strategy1)))
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", dataset_strategy="full_batch")
 
    x = Tensor(np.ones([128, 32]), dtype=ms.float16)
    y = Tensor(np.ones([32, 64]), dtype=ms.float16)
    b = Tensor(np.ones([64, 64]), dtype=ms.float32)
 
    # compile_net(net, x, y, b)
    net.set_train()
    _cell_graph_executor.compile(net, x, y, b)
 
    parm1_dependency_list = ['PrimFunc_Cast', 0, 0, '_MirrorOperator']
    step_parallel_end_path = find_ir_file_path(graph_path, "step_parallel_end")
    check_node_dependency_backward_search(step_parallel_end_path, 50, parm1_dependency_list)
 
 
def test_gradient_fp32_sync_false():
    import re
    import numpy as np
 
    import mindspore as msm
    import mindspore.nn as nn
    from mindspore import Tensor
    from mindspore import context
    from mindspore.common.api import _cell_graph_executor
    from mindspore.ops import composite as C
    from mindspore.ops import operations as P
    from mindspore.ops.operations.math_ops import BesselJ0, BesselJ1, BesselI0, BesselI1
    from tests.ut.python.ops.test_math_ops import VirtualLoss
 
    grad_all = C.GradOperation(get_all=True)
 
    class Net(nn.Cell):
        def __init__(self, strategy1):
            super().__init__()
            self.matmul = P.MatMul().shard(strategy1)
            self.cast = P.Cast()
            from mindspore import Tensor, Parameter
            self.y = Parameter(Tensor(np.ones([32, 64]), dtype=ms.float16))
            self.b = Parameter(Tensor(np.ones([64, 64]), dtype=ms.float32))
 
        def construct(self, x, y, b):
            out = self.matmul(x, self.y)
            b = self.cast(self.b, ms.float16)
            out = self.matmul(out, b)
            return out
        
    class NetWithLoss(nn.Cell):
        def __init__(self, network):
            super(NetWithLoss, self).__init__()
            self.loss = VirtualLoss()
            self.network = network
 
        def construct(self, x, y, b):
            predict = self.network(x, y, b)
            return self.loss(predict)
 
    class GradWrap(nn.Cell):
        def __init__(self, network):
            super(GradWrap, self).__init__()
            self.network = network
 
        def construct(self, x, y, b):
            return grad_all(self.network)(x, y, b)
 
    graph_path = "./test_context/test_gradient_fp32_sync_graphs"
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    context.set_auto_parallel_context(device_num=8, global_rank=0, gradient_fp32_sync=False)
    strategy1 = ((2, 2), (2, 2))
    net = GradWrap(NetWithLoss(Net(strategy1)))
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", dataset_strategy="full_batch")
 
    x = Tensor(np.ones([128, 32]), dtype=ms.float16)
    y = Tensor(np.ones([32, 64]), dtype=ms.float16)
    b = Tensor(np.ones([64, 64]), dtype=ms.float32)
 
    # compile_net(net, x, y, b)
    net.set_train()
    _cell_graph_executor.compile(net, x, y, b)
 
    parm1_dependency_list = ['_MirrorOperator', 0, 'PrimFunc_Cast']
    step_parallel_end_path = find_ir_file_path(graph_path, "step_parallel_end")
    check_node_dependency_backward_search(step_parallel_end_path, 50, parm1_dependency_list)
 
 
def test_layout_dump_local_norm_true():
    """
    Feature: config layout for dynamic shape, dump_local_norm is true
    Description: no redistribution, 'Print("dump local norm: ", "w2", %13)' is in validate.ir
    Expectation: compile success, check_node_attrs_pair pass
    """
    class DynamicMulNet(Cell):
        def __init__(self, strategy1):
            super().__init__()
            self.mul = P.Mul().shard(strategy1)
            layout = Layout((8, 1, 1), ("dp", "mp", "xp"))
            layout1 = (layout("dp", "mp", "xp"),)
 
            self.gelu = P.GeLU().shard(layout1)
            self.w = Parameter(Tensor(np.ones([1]), dtype=ms.float32), "w2")
 
        def construct(self, x, y):
            out = self.mul(x, self.w)
            out = self.gelu(out)
            return out
 
    graph_path = "./test_context/test_dump_local_norm_true_graphs"
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    strategy1 = ((8, 1, 1), (1,))
    context.set_auto_parallel_context(device_num=8, global_rank=0, gradients_mean=False, full_batch=True, dump_local_norm=True)
 
    net = DynamicMulNet(strategy1)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel")
 
    x = Tensor(shape=[16, None, 1], dtype=ms.float32)
    y = Tensor(shape=[None, None, None], dtype=ms.float32)
 
    net.set_inputs(x, y)
    # phase, _ = compile_net(net, x, y)
    optimizer = Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    train_net = TrainOneStepCell(net, optimizer)
    train_net.set_train()
    train_net.set_inputs(x, y)
    phase, _ = _cell_graph_executor.compile(train_net, x, y)
    context.reset_auto_parallel_context()
    # return phase, train_net
 
    validator = ParallelValidator(net, phase)
    assert validator.check_node_inputs_has('GeLU-0', ['Mul-0'])
    
    validate_ir = find_ir_file_path(graph_path, "validate")
    dict = {'"dump local norm: ", "w2"': 1}
    check_pairs = {"Print": dict}
    check_node_attrs_pair(validate_ir, check_pairs)
 
 
def test_layout_dump_local_norm_false():
    """
    Feature: config layout for dynamic shape, dump_local_norm is false
    Description: no redistribution, 'Print("dump local norm: ", "w2", %13)' is not in validate.ir
    Expectation: compile success, raise Exception in check_node_attrs_pair
    """
    class DynamicMulNet(Cell):
        def __init__(self, strategy1):
            super().__init__()
            self.mul = P.Mul().shard(strategy1)
            layout = Layout((8, 1, 1), ("dp", "mp", "xp"))
            layout1 = (layout("dp", "mp", "xp"),)
 
            self.gelu = P.GeLU().shard(layout1)
            self.w = Parameter(Tensor(np.ones([1]), dtype=ms.float32), "w2")
 
        def construct(self, x, y):
            out = self.mul(x, self.w)
            out = self.gelu(out)
            return out
 
    graph_path = "./test_context/test_dump_local_norm_false_graphs"
    context.set_context(save_graphs=True, save_graphs_path=graph_path)
    remove_files(graph_path)
 
    strategy1 = ((8, 1, 1), (1,))
    context.set_auto_parallel_context(device_num=8, global_rank=0, gradients_mean=False, full_batch=True, dump_local_norm=False)
 
    net = DynamicMulNet(strategy1)
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel")
 
    x = Tensor(shape=[16, None, 1], dtype=ms.float32)
    y = Tensor(shape=[None, None, None], dtype=ms.float32)
 
    net.set_inputs(x, y)
    # phase, _ = compile_net(net, x, y)
    optimizer = Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    train_net = TrainOneStepCell(net, optimizer)
    train_net.set_train()
    train_net.set_inputs(x, y)
    phase, _ = _cell_graph_executor.compile(train_net, x, y)
    context.reset_auto_parallel_context()
    # return phase, train_net
 
    validator = ParallelValidator(net, phase)
    assert validator.check_node_inputs_has('GeLU-0', ['Mul-0'])
    
    validate_ir = find_ir_file_path(graph_path, "validate")
    dict = {'"dump local norm: ", "w2"': 1}
    check_pairs = {"Print": dict}
    with pytest.raises(Exception):
        check_node_attrs_pair(validate_ir, check_pairs)
 