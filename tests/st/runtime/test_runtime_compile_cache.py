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

import sys
import numpy as np
import os
import re
import shutil
import subprocess
import hashlib
import time
import mindspore.nn as nn
from mindspore import context
from mindspore import Tensor, Parameter
from mindspore import dtype as mstype
from mindspore.ops import operations as P
from tests.st.utils import test_utils
from tests.mark_utils import arg_mark
from mindspore import jit
from mindspore.common.api import _cell_graph_executor

context.set_context(device_target="Ascend")
context.set_context(jit_config={"jit_level": "O0"})
context.set_context(enable_compile_cache=True, compile_cache_path=sys.argv[0])

class NetWithWeights(nn.Cell):
    def __init__(self):
        super(NetWithWeights, self).__init__()
        self.matmul = P.MatMul()
        self.a = Parameter(Tensor(np.array([2.0], np.float32)), name='a')
        self.z = Parameter(Tensor(np.array([1.0], np.float32)), name='z')

    def construct(self, x, y):
        x = x * self.z
        y = y * self.a
        out = self.matmul(x, y)
        return out


def run_simple_net_with_weights():
    x = Tensor([[0.8, 0.6, 0.2], [1.8, 1.3, 1.1]], dtype=mstype.float32)
    y = Tensor([[0.11, 3.3, 1.1], [1.1, 0.2, 1.4], [1.1, 2.2, 0.3]], dtype=mstype.float32)
    net = NetWithWeights()
    output = net(x, y)
    print("runtime_l", output, "runtime_r")
    print("runtime_l", output.asnumpy().shape, "runtime_r")


class NetWithControlFlow(nn.Cell):
    def __init__(self):
        super(NetWithControlFlow, self).__init__()
        self.mul = P.Mul()
        self.add = P.Add()
        param_a = np.full((1,), 5, dtype=np.float32)
        self.param_a = Parameter(Tensor(param_a), name='a')
        param_b = np.full((1,), 4, dtype=np.float32)
        self.param_b = Parameter(Tensor(param_b), name='b')

    def construct(self, x):
        if self.param_a > self.param_b:
            x = self.mul(x, 2)
            for _ in range(0, 5):
                x = self.add(x, x)
                self.param_b += 1
        return x


def run_net_with_control_flow():
    x = Tensor([10], mstype.int32)
    net = NetWithControlFlow()
    output = net(x)
    print("runtime_l", output, "runtime_r")
    print("runtime_l", output.asnumpy().shape, "runtime_r")


@jit
def run_net_only_function(input_x, input_y):
    output = input_x + input_x * input_y
    print("runtime_l", output, "runtime_r")
    print("runtime_l", output.asnumpy().shape, "runtime_r")


class ResidualBlock(nn.Cell):
    """
    residual Block
    """
    expansion = 4

    def __init__(self,
                 in_channels,
                 out_channels,
                 stride=1,
                 down_sample=False):
        super(ResidualBlock, self).__init__()

        out_chls = out_channels // self.expansion
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, pad_mode='pad')
        self.bn1 = nn.BatchNorm2d(out_chls)

        self.conv2 = nn.Conv2d(out_chls, out_chls, stride=1, padding=1, pad_mode='pad')
        self.bn2 = nn.BatchNorm2d(out_chls)

        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, pad_mode='pad')
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU()
        self.downsample = down_sample

        self.conv_down_sample = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, pad_mode='pad')
        self.bn_down_sample = nn.BatchNorm2d(out_channels)
        self.add = P.Add()

    def construct(self, x):
        """
        :param x:
        :return:
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample:
            identity = self.conv_down_sample(identity)
            identity = self.bn_down_sample(identity)

        out = self.add(out, identity)
        out = self.relu(out)

        return out


class ResNet50(nn.Cell):
    """
    resnet nn.Cell
    """

    def __init__(self, block, num_classes=100):
        super(ResNet50, self).__init__()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, pad_mode='pad')
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='valid')

        self.layer1 = self.MakeLayer(
            block, 3, in_channels=64, out_channels=256, stride=1)
        self.layer2 = self.MakeLayer(
            block, 4, in_channels=256, out_channels=512, stride=2)
        self.layer3 = self.MakeLayer(
            block, 6, in_channels=512, out_channels=1024, stride=2)
        self.layer4 = self.MakeLayer(
            block, 3, in_channels=1024, out_channels=2048, stride=2)

        self.avgpool = nn.AvgPool2d(7, 1)
        self.flatten = P.Flatten()
        self.fc = nn.Dense(512 * block.expansion, num_classes)

    def MakeLayer(self, block, layer_num, in_channels, out_channels, stride):
        """
        make block layer
        :param block:
        :param layer_num:
        :param in_channels:
        :param out_channels:
        :param stride:
        :return:
        """
        layers = []
        resblk = block(in_channels, out_channels,
                       stride=stride, down_sample=True)
        layers.append(resblk)

        for _ in range(1, layer_num):
            resblk = block(out_channels, out_channels, stride=1)
            layers.append(resblk)

        return nn.SequentialCell(layers)

    def construct(self, x):
        """
        :param x:
        :return:
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)

        return x


def run_resnet_infer():
    net = ResNet50(ResidualBlock, 10)
    inp = Tensor(np.ones([1, 3, 224, 224]).astype(np.float32))
    start_time = time.time()
    _cell_graph_executor.compile(net, inp)
    end_time = time.time()
    cost_time = end_time - start_time
    print("cost_time_with_compile_cache:", cost_time)
    print("runtime_l", "runtime_r")
    print("runtime_l", "runtime_r")


match_output = re.compile(r'runtime_l(.*?)runtime_r', re.S)
match_num = re.compile(r'\d+\.?\d*', re.S)


def check_log(role, log_name, str_to_check):
    assert os.path.exists(role + "/" + log_name)
    with open(role + "/" + log_name, "r") as f:
        data = f.read()
    assert str_to_check in data


def clear_and_make_run_dir(dir_path):
    shutil.rmtree(dir_path, ignore_errors=True)
    assert not os.path.exists(dir_path)
    os.mkdir(dir_path)
    assert os.path.exists(dir_path)


def check_backend_compile_cache_files(cache_path):
    assert os.path.exists(cache_path)
    # Funcgraph
    assert os.path.exists(cache_path + "/rank_0/graph_cache/compile_dependency.hash")
    assert os.path.exists(cache_path + "/rank_0/graph_cache/compile_cache_0.mindir")
    # Kernelgraph
    assert os.path.exists(cache_path + "/rank_0/graph_cache/backend_compile_cache_0.json")
    assert os.path.exists(cache_path + "/rank_0/graph_cache/backend_compile_cache_0.mindir")


def get_hash_file_md5(cache_path):
    hash_file_path = cache_path + "/rank_0/graph_cache/compile_dependency.hash"
    assert os.path.exists(hash_file_path)
    hash_alg = hashlib.md5()
    with open(hash_file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_alg.update(chunk)
    computed_hash = hash_alg.hexdigest()
    return computed_hash


def check_hash_file(cache_path, first_run_hash):
    assert os.path.exists(cache_path)
    hash_file_path = cache_path + "/rank_0/graph_cache/compile_dependency.hash"
    assert os.path.exists(hash_file_path)
    hash_alg = hashlib.md5()
    with open(hash_file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_alg.update(chunk)
    computed_hash = hash_alg.hexdigest()
    return computed_hash == first_run_hash


def run_twice_with_same_network(cache_path, log_file_name_first, log_file_name_second):
    # Clear compile cache folder and log files
    if os.path.exists(cache_path):
        shutil.rmtree(cache_path)
    if os.path.exists(log_file_name_first):
        os.remove(log_file_name_first)
    if os.path.exists(log_file_name_second):
        os.remove(log_file_name_second)
    assert not os.path.exists(cache_path)
    assert not os.path.exists(log_file_name_first)
    assert not os.path.exists(log_file_name_second)

    # First run without compile cache
    cmd_first = f"export MS_COMPILER_CACHE_ENABLE=1; export GLOG_v=1; " + " '" + cache_path + "' > " + log_file_name_first + " 2>&1"
    subprocess.check_output(cmd_first, shell=True)
    assert os.path.exists(log_file_name_first)
    assert os.path.exists(cache_path)
    with open(log_file_name_first, "r") as f_first:
        data_first = f_first.read()

    # First run check compile cache end and save compile cache
    assert "[PROF]save_backend_compile_cache " in data_first
    assert "Status record: construct the graph compiler info." in data_first
    assert "Status record: end compile function graph:" in data_first
    assert data_first.count("[PROF]compile_backend_graph cost") == 2

    # Take out the result of the first run
    match_output_first = re.findall(match_output, data_first)
    assert len(match_output_first) == 2
    nums_first = re.findall(match_num, match_output_first[0])
    array_first = np.array([float(x) for x in nums_first])
    shape_first = re.findall(match_num, match_output_first[1])
    array_shape_first = np.array([int(x) for x in shape_first])

    # Check .mindir .json before second run with compile cache
    check_backend_compile_cache_files(cache_path)
    # Check hash is same before second run with compile cache
    first_run_hash = get_hash_file_md5(cache_path)
    hash_issam = check_hash_file(cache_path, first_run_hash)
    if not hash_issam:
        print(f'Hash file is not same.')
    assert hash_issam


    # Second run with compile cache
    cmd_second = f"export GLOG_v=1; " + " '" + cache_path + "' > " + log_file_name_second + " 2>&1"
    subprocess.check_output(cmd_second, shell=True)
    assert os.path.exists(log_file_name_second)
    with open(log_file_name_second, "r") as f_second:
        data_second = f_second.read()

    # Second run can compile cache
    assert "Enable backend compile cache." in data_second
    assert "Status record: Start load backend kernel graph." in data_second
    assert "Status record: End load backend kernel graph." in data_second
    assert data_second.count("[PROF]Load_backend_compile_cache") == 2

    # Take out the result of the second run
    match_output_second = re.findall(match_output, data_second)
    assert len(match_output_second) == 2
    nums_second = re.findall(match_num, match_output_second[0])
    array_second = np.array([float(x) for x in nums_second])
    shape_second = re.findall(match_num, match_output_second[1])
    array_shape_second = np.array([int(x) for x in shape_second])

    assert np.allclose(array_first, array_second, 0.0001, 0.0001)
    assert (array_shape_first == array_shape_second).all()

    # Clean files
    os.remove(log_file_name_first)
    os.remove(log_file_name_second)
    shutil.rmtree(cache_path)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_compile_cache_load_weights():
    """
    Feature: compile cache.
    Description: test whether the compile cache can load the value of parameters successfully.
    Expectation: success.
    """
    run_simple_net_with_weights()
    run_twice_with_same_network("./weight", "weight_first.txt", "weight_second.txt")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@test_utils.run_test_with_On
def test_compile_cache_net_with_control_flow():
    """
    Feature: compile cache.
    Description: test whether the compile cache can load ref type parameter correctly.
    Expectation: success.
    """
    run_net_with_control_flow()
    run_twice_with_same_network("./control_flow", "control_net_first.txt", "control_net_second.txt")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_compile_cache_ms_function():
    """
    Feature: compile cache.
    Description: test whether the compile cache function can run successfully in the compilation of ms_function.
    Expectation: success.
    """
    x = Tensor(np.array([1]).astype(np.float32))
    y = Tensor(np.array([2]).astype(np.float32))
    run_net_only_function(x, y)
    run_twice_with_same_network("./lenet_ms_function", "lenet_ms_first.txt", "lenet_ms_second.txt")


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_resnet_infer_compile_cache():
    """
    Feature: support compile cache in inference scenarios.
    Description: support compile cache in inference scenarios.
    Expectation: success.
    """
    run_resnet_infer()
    run_twice_with_same_network("./resnet_infer", "resnet_infer_first.txt", "resnet_infer_second.txt")
