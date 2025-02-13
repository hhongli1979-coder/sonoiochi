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
import pytest
import numpy as np
from mindspore import context
from mindspore import context, nn, Tensor, ops
from mindspore._c_expression import MSContext

data_dir=os.path.join(os.path.abspath(os.path.dirname(__file__)), "data/quant_linear_sparse")

class QuantLinearSparseNet(nn.Cell):
	def __init__(self):
		super().__init__()
		self.quant_linear_sparse = ops.auto_generate.QuantLinearSparse()
	def construct(self, x, weight, deqScale, compressIdx, bias):
		return self.quant_linear_sparse(x, weight, deqScale, compressIdx, bias)


def golden_np(x, weight, bias, deqScale):
	return (x.astype(np.float32) @ weight.astype(np.float32).transpose() + bias) * deqScale


def quant_linear_sparse_net(m, k, n):
	np.random.seed(0)
	x_np = np.random.randint(-5, 5, (m, k)).astype(np.int8)
	x = Tensor(x_np)
	weight_np = np.load("{0}/{1}".format(data_dir, 'inputs/input1_1_0.npy'))
	weight_compressed_np = np.load("{0}/{1}".format(data_dir,'inputs/input1_2_0.npy'))
	weight_compressed = Tensor(weight_compressed_np)
	bias_np = np.random.randint(-2, 2, (n,)).astype(np.int32)
	bias = Tensor(bias_np)
	deqScale_golden_np = np.random.randint(-10, 10, (n,)).astype(np.int32).astype(np.float32)
	deqScale_input_np = np.frombuffer(deqScale_golden_np.tobytes(), dtype=np.uint32).astype(np.int64)
	deqScaleInput = Tensor(deqScale_input_np)
	compressIdx_np = np.load("{0}/{1}".format(data_dir,'inputs/input4_0.npy'))
	compressIdx = Tensor(compressIdx_np)
	run_np(bias_np, deqScale_golden_np, weight_np, x_np)
	run_sparse(bias, compressIdx, deqScaleInput, weight_compressed, x)


def run_np(bias_np, deqScale_golden_np, weight_np, x_np):
	golden_np_out = golden_np(x_np, weight_np, bias_np, deqScale_golden_np)
	print('golden_np_out')
	print(golden_np_out)


def run_sparse(bias, compressIdx, deqScaleInput, weight_compressed, x):
	sparse_net = QuantLinearSparseNet()
	quant_linear_sparse_out = sparse_net(x, weight_compressed, deqScaleInput, compressIdx, bias)
	print('quant_linear_sparse_out')
	print(quant_linear_sparse_out)
	print(quant_linear_sparse_out.shape)


@pytest.mark.level0
@pytest.mark.skipif(MSContext.get_instance().get_ascend_soc_version() != "ascend310p", reason="support ascend310p")
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize("m,k,n", [[1, 32, 32]])
def test_quant_linear_sparse(m, k, n):
	"""
	Feature: test quant_linear_sparse operator in graph mode.
	Description: test quant_linear_sparse float.
	Expectation: the result is correct
	"""
	context.set_context(device_target="Ascend", jit_config={"jit_level": "O0", "infer_boost": "on"})
	quant_linear_sparse_net(m, k, n)