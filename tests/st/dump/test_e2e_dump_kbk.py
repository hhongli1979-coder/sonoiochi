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

import os
import sys
import tempfile
import glob
import shutil
import pytest
import numpy as np
import csv
from pathlib import Path
import mindspore
import mindspore.context as context
import mindspore.ops as ops
from mindspore import dataset as ds
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.nn import Cell, Dense, SoftmaxCrossEntropyWithLogits, WithLossCell
from tests.security_utils import security_off_wrap
from dump_test_utils import generate_dump_json, check_dump_structure


class ConvNet(nn.Cell):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.conv2 = ops.Conv2D(out_channel=3, kernel_size=1)

    def construct(self, x, weight):
        return self.conv2(x, weight)


def run_trans_flag(test_name):
    if sys.platform != 'linux':
        return
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp_dir:
        dump_path = os.path.join(tmp_dir, test_name)
        dump_config_path = os.path.join(tmp_dir, '{}.json'.format(test_name))
        generate_dump_json(dump_path, dump_config_path, test_name)
        os.environ['MINDSPORE_DUMP_CONFIG'] = dump_config_path
        if os.path.isdir(dump_path):
            shutil.rmtree(dump_path)
        net = ConvNet()
        tensor = Tensor(np.ones([1, 3, 3, 3]), mindspore.float32)
        weight = Tensor(np.ones([3, 3, 1, 1]), mindspore.float32)
        expect = net(tensor, weight)
        check_dump_structure(dump_path, dump_config_path, 1, 1, 1)
        dump_data_path = os.path.join(dump_path, 'rank_0', 'Net', '0', '0')
        assert os.path.exists(dump_data_path)
        if test_name == "test_e2e_dump_trans_true":
            # tensor data in host format.
            output_name = "Conv2D.Conv2D-op*.0.0.*.output.0.DefaultFormat.npy"
            output_path = glob.glob(os.path.join(dump_data_path, output_name))[0]
            real_path = os.path.realpath(output_path)
            output = np.load(real_path)
            assert output.shape == (1, 3, 3, 3)
            assert np.array_equal(output, expect)
        elif test_name == "test_e2e_dump_trans_false":
            # tensor data in device format.
            output_name = "Conv2D.Conv2D-op*.0.0.*.output.0.NC1HWC0.npy"
            output_path = glob.glob(os.path.join(dump_data_path, output_name))[0]
            real_path = os.path.realpath(output_path)
            output = np.load(real_path)
            assert output.shape == (1, 1, 3, 3, 16)
        else:
            # tensor data in host format.
            output_name = "Conv2D.Conv2D-op*.*.*.*.output.0.NCHW.npy"
            output_path = glob.glob(os.path.join(dump_data_path, output_name))[0]
            real_path = os.path.realpath(output_path)
            output = np.load(real_path)
            assert output.shape == (1, 3, 3, 3)
            assert np.array_equal(output, expect)
        del os.environ['MINDSPORE_DUMP_CONFIG']

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@security_off_wrap
def test_ascend_kernel_by_kernel_trans_true():
    """
    Feature: Ascend kernel by kernel dump.
    Description: Test kernel by kernel dump in Ascend with trans_flag is configured to true.
    Expectation: Dump files has tensor data in host format (4 dimensions).
    """
    os.environ['GRAPH_OP_RUN'] = "1"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    run_trans_flag("test_e2e_dump_trans_true")
    del os.environ['GRAPH_OP_RUN']


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@security_off_wrap
def test_ascend_kernel_by_kernel_trans_false():
    """
    Feature: Ascend kernel by kernel dump.
    Description: Test kernel by kernel dump in Ascend with trans_flag is configured to false.
    Expectation: Dump files has tensor data in device format.
    """
    os.environ['GRAPH_OP_RUN'] = "1"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    run_trans_flag("test_e2e_dump_trans_false")
    del os.environ['GRAPH_OP_RUN']


def dataset_generator():
    for i in range(1, 10):
        yield np.ones((32, 2 * i), dtype=np.float32), np.ones((32, 2 * i), dtype=np.float32)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.add = P.Add()
        self.shape = P.Shape()
        self.reshape = P.Reshape()

    def construct(self, x_, y_):
        val = self.add(x_, y_)
        size = self.shape(val)
        res = self.reshape(val, size)
        return res


def run_e2e_dump_dynamic_shape():
    if sys.platform != 'linux':
        return
    network = Net()
    dataset = ds.GeneratorDataset(dataset_generator, ['data1', 'data2'])
    t0 = Tensor(dtype=mindspore.float32, shape=[32, None])
    t1 = Tensor(dtype=mindspore.float32, shape=[32, None])
    network.set_inputs(t0, t1)
    model = Model(network)
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp_dir:
        dump_path = os.path.join(tmp_dir, 'e2e_dump')
        dump_config_path = os.path.join(tmp_dir, 'e2e_dump.json')
        generate_dump_json(dump_path, dump_config_path, 'test_e2e_dump')
        os.environ['MINDSPORE_DUMP_CONFIG'] = dump_config_path
        dump_file_path = os.path.join(dump_path, 'rank_0', 'Net', '1', '0')
        if os.path.isdir(dump_path):
            shutil.rmtree(dump_path)
        model.train(10, dataset, dataset_sink_mode=True)
        for _ in range(3):
            if not os.path.exists(dump_file_path):
                time.sleep(2)
        check_dump_structure(dump_path, dump_config_path, 1, 1, 1, [1])
        assert os.listdir(dump_file_path)
        output_name = "Add.*Add-op*.0.*.*.output.0.DefaultFormat.npy"
        output_path = glob.glob(os.path.join(dump_file_path, output_name))[0]
        real_path = os.path.realpath(output_path)
        output = np.load(real_path)
        expect = np.ones((32, 2), dtype=np.float32) * 2
        assert output.dtype == expect.dtype
        assert np.array_equal(output, expect)
        del os.environ['MINDSPORE_DUMP_CONFIG']


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@security_off_wrap
def test_e2e_dump_dynamic_shape():
    """
    Feature: e2e dump on Ascend.
    Description: test e2e dump with dynamic shape net.
    Expectation: dump data are generated as npy.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    run_e2e_dump_dynamic_shape()


class ReluReduceMeanDenseRelu(Cell):
    def __init__(self, kernel, bias, in_channel, num_class):
        super().__init__()
        self.relu = P.ReLU()
        self.mean = P.ReduceMean(keep_dims=False)
        self.dense = Dense(in_channel, num_class, kernel, bias)

    def construct(self, x_):
        x_ = self.relu(x_)
        x_ = self.mean(x_, (2, 3))
        x_ = self.dense(x_)
        x_ = self.relu(x_)
        return x_


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@security_off_wrap
def test_e2e_dump_net_multi_layer_mode1_dynamic_shape():
    """
    Feature: e2e dump on Ascend.
    Description: test e2e dump with a multi_layer_model.
    Expectation: dump data are generated as npy.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp_dir:
        dump_path = os.path.join(tmp_dir, 'e2e_dump_net_multi_layer_mode1')
        json_file_path = os.path.join(tmp_dir, "test_e2e_dump_net_multi_layer_mode1.json")
        generate_dump_json(dump_path, json_file_path, 'test_e2e_dump_net_multi_layer_mode1')
        os.environ['MINDSPORE_DUMP_CONFIG'] = json_file_path
        weight = Tensor(np.ones((1000, 2048)).astype(np.float32))
        bias = Tensor(np.ones((1000,)).astype(np.float32))
        net = ReluReduceMeanDenseRelu(weight, bias, 2048, 1000)
        criterion = SoftmaxCrossEntropyWithLogits(sparse=False)
        net_with_criterion = WithLossCell(net, criterion)
        input_dynamic = Tensor(shape=[None, 2048, 7, 7], dtype=mindspore.float32)
        label_dynamic = Tensor(shape=[None, 1000], dtype=mindspore.float32)
        inputs = Tensor(np.random.randn(32, 2048, 7, 7).astype(np.float32))
        label = Tensor(np.zeros(shape=(32, 1000)).astype(np.float32))
        net_with_criterion.set_inputs(input_dynamic, label_dynamic)
        net_dict = net_with_criterion(inputs, label)
        dump_file_path = os.path.join(dump_path, 'rank_0', 'Net', '0', '0')
        dump_file_name = list(Path(dump_file_path).rglob("*SoftmaxCrossEntropyWithLogits*.output.0.*.npy"))[0]
        dump_file_full_path = os.path.join(dump_file_path, dump_file_name)
        dump_result = np.load(dump_file_full_path)
        for index, value in enumerate(net_dict):
            assert value.asnumpy() == dump_result[index]
        del os.environ['MINDSPORE_DUMP_CONFIG']


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@security_off_wrap
def test_dump_with_diagnostic_path():
    """
    Feature: e2e dump on Ascend with path not set (set to empty).
    Description: test e2e dump when path is not set (set to empty) in dump json file and MS_DIAGNOSTIC_DATA_PATH is set.
    Expectation: Data is expected to be dumped into MS_DIAGNOSTIC_DATA_PATH/debug_dump.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp_dir:
        dump_config_path = os.path.join(tmp_dir, 'e2e_dump.json')
        generate_dump_json('', dump_config_path, 'test_e2e_dump')
        os.environ['MINDSPORE_DUMP_CONFIG'] = dump_config_path
        diagnose_path = os.path.join(tmp_dir, 'e2e_dump')
        os.environ['MS_DIAGNOSTIC_DATA_PATH'] = diagnose_path
        dump_file_path = os.path.join(diagnose_path, 'debug_dump', 'rank_0', 'Net', '0', '0')
        if os.path.isdir(diagnose_path):
            shutil.rmtree(diagnose_path)
        add = Net()
        inputx_dynamic = Tensor(shape=[None, 100], dtype=mindspore.float32)
        inputy_dynamic = Tensor(shape=[None, 100], dtype=mindspore.float32)
        add.set_inputs(inputx_dynamic, inputy_dynamic)
        x = Tensor(np.random.randn(10, 100).astype(np.float32))
        y = Tensor(np.random.randn(10, 100).astype(np.float32))
        add(Tensor(x), Tensor(y))
        output_name = "Add.Add-op*.0.*.*.output.0.DefaultFormat.npy"
        output_path = glob.glob(os.path.join(dump_file_path, output_name))[0]
        assert os.path.isfile(output_path)
        input_name0 = "Add.Add-op*.0.*.*.input.0.DefaultFormat.npy"
        input_path0 = glob.glob(os.path.join(dump_file_path, input_name0))[0]
        assert os.path.isfile(input_path0)
        input_name1 = "Add.Add-op*.0.*.*.input.1.DefaultFormat.npy"
        input_path1 = glob.glob(os.path.join(dump_file_path, input_name1))[0]
        assert os.path.isfile(input_path1)
        del os.environ['MINDSPORE_DUMP_CONFIG']
        del os.environ['MS_DIAGNOSTIC_DATA_PATH']


def run_e2e_dump_execution_graph():
    """Run e2e dump and check execution order."""
    if sys.platform != 'linux':
        return
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp_dir:
        dump_path = os.path.join(tmp_dir, 'e2e_dump_exe_graph')
        dump_config_path = os.path.join(tmp_dir, 'e2e_dump.json')
        generate_dump_json(dump_path, dump_config_path, 'test_e2e_dump')
        os.environ['MINDSPORE_DUMP_CONFIG'] = dump_config_path
        if os.path.isdir(dump_path):
            shutil.rmtree(dump_path)
        add = Net()
        inputx_dynamic = Tensor(shape=[None, 100], dtype=mindspore.float32)
        inputy_dynamic = Tensor(shape=[None, 100], dtype=mindspore.float32)
        add.set_inputs(inputx_dynamic, inputy_dynamic)
        x = Tensor(np.random.randn(10, 100).astype(np.float32))
        y = Tensor(np.random.randn(10, 100).astype(np.float32))
        add(Tensor(x), Tensor(y))
        exe_graph_path = os.path.join(dump_path, 'rank_0', 'execution_order')
        assert len(os.listdir(exe_graph_path)) == 2
        del os.environ['MINDSPORE_DUMP_CONFIG']


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@security_off_wrap
def test_dump_with_execution_graph():
    """
    Feature: e2e dump on Ascend saves execution graph.
    Description: test e2e dump  saves execution graph.
    Expectation: ms_execution_order_graph_0.csv and ms_global_execution_order_graph_0.csv are expected to be dumped into
    folder execution_order.
    """
    context.set_context(mode=context.GRAPH_MODE)
    run_e2e_dump_execution_graph()


def run_saved_data_dump(saved_data):
    if sys.platform != 'linux':
        return
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp_dir:
        dump_path = os.path.join(tmp_dir, "test_e2e_saved_data_kbk")
        dump_config_path = os.path.join(tmp_dir, '{}.json'.format("test_e2e_saved_data_kbk"))
        generate_dump_json(dump_path, dump_config_path, "test_e2e_saved_data_kbk")
        os.environ['MINDSPORE_DUMP_CONFIG'] = dump_config_path
        if os.path.isdir(dump_path):
            shutil.rmtree(dump_path)
        net = ConvNet()
        tensor = Tensor(np.ones([1, 3, 3, 3]), mindspore.float32)
        weight = Tensor(np.ones([3, 3, 1, 1]), mindspore.float32)
        expect = net(tensor, weight)
        check_dump_structure(dump_path, dump_config_path, 1, 1, 1)
        dump_data_path = os.path.join(dump_path, 'rank_0', 'Net', '0', '0')
        assert os.path.exists(dump_data_path)
        if saved_data in ["tensor", "full"]:
            # tensor data in host format.
            output_name = "Conv2D.Conv2D-op*.0.0.*.output.0.DefaultFormat.npy"
            output_path = glob.glob(os.path.join(dump_data_path, output_name))[0]
            real_path = os.path.realpath(output_path)
            output = np.load(real_path)
            assert output.shape == (1, 3, 3, 3)
            assert np.array_equal(output, expect)
        if saved_data in ["statistic", "full"]:
            # check statistic.csv
            output_name = "statistic.csv"
            output_path = glob.glob(os.path.join(dump_data_path, output_name))[0]
            real_path = os.path.realpath(output_path)
            with open(real_path) as f:
                reader = csv.DictReader(f)
                stats = list(reader)
                def get_add_node(statistic):
                    return statistic['Op Type'] == 'Conv2D'

                conv2d_statistics = list(filter(get_add_node, stats))
                num_tensors = len(conv2d_statistics)
                assert num_tensors == 3
                for tensor in add_statistics:
                    if tensor['IO'] == 'input' and tensor['Slot'] == '0':
                        assert tensor['Min Value'] == '1'
                        assert tensor['Max Value'] == '1'
                        assert tensor['Shape'] == '(1, 3, 3, 3)'
                        # assert tensor['MD5'] == 'fa85978152c7dfb5f1322082915cb050'
                    elif tensor['IO'] == 'input' and tensor['Slot'] == '1':
                        assert tensor['Min Value'] == '1'
                        assert tensor['Max Value'] == '1'
                        assert tensor['Shape'] == '(3, 3, 1, 1)'
                        # assert tensor['MD5'] == '9fd3b07ba2cfea7833f1da3a2960aadd'
                    elif tensor['IO'] == 'output' and tensor['Slot'] == '0':
                        assert tensor['Min Value'] == '8'
                        assert tensor['Max Value'] == '18'
                        assert tensor['Shape'] == '(1, 3, 3, 3)'
                        # assert tensor['MD5'] == '72bb57525231b5c8d3176bc5497f8aa0'


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@security_off_wrap
def test_ascend_statistic_dump_kernel_by_kernel():
    """
    Feature: Ascend Statistics Dump in kernel by kernel (mindRT) mode
    Description: Test Ascend statistics dump
    Expectation: Statistics are stored in statistic.csv files
    """
    # set env `GRAPH_OP_RUN`` to enable kernel-by-kernel mode.
    os.environ['GRAPH_OP_RUN'] = "1"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    run_saved_data_dump('statistic')
    del os.environ['GRAPH_OP_RUN']


@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@security_off_wrap
def test_ascend_full_dump_kernel_by_kernel():
    """
    Feature: Ascend Full Dump in kernel-by-kernel (MindRT) mode
    Description: Test Ascend full dump
    Expectation: Tensors are stored in npy files and their statistics stored in statistic.csv
    """
    os.environ['GRAPH_OP_RUN'] = "1"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    run_saved_data_dump('full')
    del os.environ['GRAPH_OP_RUN']
