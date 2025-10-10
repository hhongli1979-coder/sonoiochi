# Copyright 2025 Huawei Technologies Co., Ltd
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

import numpy as np

import mindspore as ms
from mindspore import nn, Tensor, jit, mint
from mindspore.parallel.shard import Layout
from mindspore.communication.management import init

init()


class SimpleNet(nn.Cell):
  def __init__(self):
    super().__init__()
    self.relu_1 = mint.nn.ReLU()
    self.relu_2 = mint.nn.ReLU()

  def construct(self, x):
    x = self.relu_1(x)
    x = self.relu_2(x)
    return x


class TupleNet(nn.Cell):
  def __init__(self):
    super().__init__()
    self.relu_1 = mint.nn.ReLU()
    self.relu_2 = mint.nn.ReLU()

  def construct(self, x, y):
    out_0 = self.relu_1(x)
    out_1 = self.relu_2(y)
    return (out_0, out_1)


def test_cell_shard_with_jit_1():

  in_dev_mat = Layout((2, 2), ("dp", "mp"))
  in_layout = (in_dev_mat("mp", "None"))
  out_dev_mat = Layout((2, 2), ("dp", "mp"))
  out_layout = (out_dev_mat("mp", "None"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)


def test_cell_shard_py_redist_with_jit_1():

  # no redist
  in_dev_mat = Layout((8,), ("mp",))
  in_layout = (in_dev_mat("mp", "None"))
  out_dev_mat = Layout((8,), ("mp",))
  out_layout = (out_dev_mat("mp", "None"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)


def test_cell_shard_py_redist_with_jit_2():

  # allgather redist
  in_dev_mat = Layout((8,), ("mp",))
  in_layout = (in_dev_mat("mp", "None"))
  out_dev_mat = Layout((8,), ("mp",))
  out_layout = (out_dev_mat("None", "None"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)


def test_cell_shard_py_redist_with_jit_3():

  # alltoall redist
  in_dev_mat = Layout((8,), ("mp",))
  in_layout = (in_dev_mat("mp", "None"))
  out_dev_mat = Layout((8,), ("mp",))
  out_layout = (out_dev_mat("None", "mp"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)


def test_cell_shard_py_redist_with_jit_4():

  # allconat redist
  in_dev_mat = Layout((8,), ("mp",))
  in_layout = (in_dev_mat("None", "mp"))
  out_dev_mat = Layout((8,), ("mp",))
  out_layout = (out_dev_mat("None", "None"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)


def test_cell_shard_cpp_redist_with_jit_1():

  # no redist
  in_dev_mat = Layout((8,), ("mp",))
  in_layout = (in_dev_mat("mp", "None"))
  out_dev_mat = Layout((8,), ("mp",))
  out_layout = (out_dev_mat("mp", "None"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)


def test_cell_shard_cpp_redist_with_jit_2():

  # allgather redist
  in_dev_mat = Layout((8,), ("mp",))
  in_layout = (in_dev_mat("mp", "None"))
  out_dev_mat = Layout((8,), ("mp",))
  out_layout = (out_dev_mat("None", "None"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)


def test_cell_shard_cpp_redist_with_jit_3():

  # alltoall redist
  in_dev_mat = Layout((8,), ("mp",))
  in_layout = (in_dev_mat("mp", "None"))
  out_dev_mat = Layout((8,), ("mp",))
  out_layout = (out_dev_mat("None", "mp"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)


def test_cell_shard_cpp_redist_with_jit_4():

  # allconat redist
  in_dev_mat = Layout((8,), ("mp",))
  in_layout = (in_dev_mat("None", "mp"))
  out_dev_mat = Layout((8,), ("mp",))
  out_layout = (out_dev_mat("None", "None"))

  net1 = SimpleNet()
  net1.shard(in_strategy=(in_layout,), out_strategy=(out_layout,))
  net2 = SimpleNet()
  net2.shard(in_strategy=(in_layout,))

  @jit
  def run(input_tensor):
    out1 = net1(input_tensor)
    out2 = net2(out1)
    return out2

  input_tensor = Tensor(np.random.rand(8, 8), ms.float32)
  run(input_tensor)
