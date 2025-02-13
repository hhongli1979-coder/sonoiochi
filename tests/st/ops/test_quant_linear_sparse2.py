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
import pytest
import numpy as np
import mindspore as ms
from mindspore import context, nn, Tensor, ops, Profiler
from mindspore._c_expression import MSContext
from st_utils import custom_compare

np.set_printoptions(precision=2, suppress=True, linewidth=200)

data_dir=os.path.join(os.path.abspath(os.path.dirname(__file__)), "data/quant_linear_sparse/inputs")

class QuantLinearSparseNet(nn.Cell):
	def __init__(self):
		super().__init__()
		self.quant_linear_sparse = ops.auto_generate.QuantLinearSparse()
	def construct(self, x, weight, deqScale, compressIdx, bias):
		return self.quant_linear_sparse(x, weight, deqScale, compressIdx, bias)


def golden_np(x, weight, bias, deqScale):
	return (x.astype(np.float32) @ weight.astype(np.float32).transpose() + bias) * deqScale


def run_np(bias_np, deqScale_golden_np, weight_np, x_np):
	golden_np_out = golden_np(x_np, weight_np, bias_np, deqScale_golden_np)
	return golden_np_out


def run_sparse(bias, compressIdx, deqScaleInput, weight_compressed, x, net_phase):
	sparse_net = QuantLinearSparseNet()
	sparse_net.phase = net_phase
	quant_linear_sparse_out = sparse_net(x, weight_compressed, deqScaleInput, compressIdx, bias)
	return quant_linear_sparse_out


def quant_linear_sparse_net(m, k, n, profiling=False, net_phase="increment"):
	np.random.seed(0)
	x_np = np.random.randint(-2, 3, (m, k)).astype(np.int8)
	x = Tensor(x_np)
	b_shape_str = "{}_{}_".format(k, n)
	weight_np = np.load("{0}/{1}".format(data_dir, b_shape_str + 'weight_nd.npy'))
	weight_compressed_np = np.load("{0}/{1}".format(data_dir, b_shape_str +'compress_weight.npy'))
	weight_compressed = Tensor(weight_compressed_np)
	bias_np = np.random.randint(-2, 2, (n,)).astype(np.int32)
	bias = Tensor(bias_np)
	deqScale_golden_np = np.random.randint(-10, 10, (n,)).astype(np.int32).astype(np.float32)
	deqScale_input_np = np.frombuffer(deqScale_golden_np.tobytes(), dtype=np.uint32).astype(np.int64)
	deqScaleInput = Tensor(deqScale_input_np)
	compressIdx_np = np.load("{0}/{1}".format(data_dir, b_shape_str + 'compress_idx.npy'))
	compressIdx = Tensor(compressIdx_np)
	if profiling:
			for _ in range(50):
					output = run_sparse(bias, compressIdx, deqScaleInput, weight_compressed, x, net_phase)
			return
	expect_np = run_np(bias_np, deqScale_golden_np, weight_np, x_np)
	output = run_sparse(bias, compressIdx, deqScaleInput, weight_compressed, x, net_phase)
	output_np = output.asnumpy()
	result = custom_compare(output_np, expect_np, mstype=ms.float16)
	assert result, "compare correct."


@pytest.mark.level0
@pytest.mark.skipif(MSContext.get_instance().get_ascend_soc_version() != "ascend310p", reason="support ascend310p")
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize("m,k,n", [[16, 128, 256], [256, 128, 256], [2048, 128, 256], [1, 2048, 1024], [36, 2048, 1024], [1024, 2048, 1024]])
def test_quant_linear_sparse_NZ_input(m, k, n):
	"""
	Feature: test quant_linear_sparse operator in graph mode.
	Description: test quant_linear_sparse float.
	Expectation: the result is correct
	"""
	context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", jit_config={"jit_level": "O0", "infer_boost": "on"})
	context.set_context(save_graphs=True, save_graphs_path="./sparse_graph")
	quant_linear_sparse_net(m, k, n, net_phase="prefill")

@pytest.mark.level0
@pytest.mark.skipif(MSContext.get_instance().get_ascend_soc_version() != "ascend310p", reason="support ascend310p")
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize("m,k,n", [[32, 128, 256], [128, 128, 256], [1024, 128, 256], [16, 2048, 1024], [64, 2048, 1024], [512, 2048, 1024]])
def test_quant_linear_sparse_ND_input(m, k, n):
	"""
	Feature: test quant_linear_sparse operator in graph mode.
	Description: test quant_linear_sparse float.
	Expectation: the result is correct
	"""
	context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", jit_config={"jit_level": "O0", "infer_boost": "on"})
	context.set_context(save_graphs=True, save_graphs_path="./sparse_graph")
	quant_linear_sparse_net(m, k, n, net_phase="increment")


@pytest.mark.level2
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize("prof_flag_str", [0, 1])
def test_linear_sparse_in_real_shape_increment_card2(prof_flag_str):
		"""
		Feature: test matmul operator in graph mode
		Description: test matmul.
		Expectation: the result is correct
		"""
		prof_flag = bool(int(prof_flag_str))
		context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", jit_config={"jit_level": "O0", "infer_boost": "on"})
		profiler = Profiler(start_profile=False, output_path="profiler")
		profiler.start()
		# 没npy文件，先注释了
		# quant_linear_sparse_net(1, 4096, 3072, profiling=prof_flag)
		# quant_linear_sparse_net(1, 2048, 4096, profiling=prof_flag)
		# quant_linear_sparse_net(1, 4096, 16512, profiling=prof_flag)
		# quant_linear_sparse_net(16, 4096, 3072, profiling=prof_flag)
		# quant_linear_sparse_net(16, 2048, 4096, profiling=prof_flag)
		# quant_linear_sparse_net(16, 4096, 16512, profiling=prof_flag)
		# quant_linear_sparse_net(48, 4096, 3072, profiling=prof_flag)
		# quant_linear_sparse_net(48, 2048, 4096, profiling=prof_flag)
		# quant_linear_sparse_net(48, 4096, 16512, profiling=prof_flag)
		# quant_linear_sparse_net(128, 4096, 3072, profiling=prof_flag)
		# quant_linear_sparse_net(128, 2048, 4096, profiling=prof_flag)
		# quant_linear_sparse_net(128, 4096, 16512, profiling=prof_flag)
		# quant_linear_sparse_net(256, 4096, 3072, profiling=prof_flag)
		# quant_linear_sparse_net(256, 2048, 4096, profiling=prof_flag)
		# quant_linear_sparse_net(256, 4096, 16512, profiling=prof_flag)
		profiler.stop()
		profiler.analyse()


@pytest.mark.level2
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize("prof_flag_str", [0, 1])
def test_linear_sparse_in_real_shape_prefill_card2(prof_flag_str):
		"""
		Feature: test matmul operator in graph mode
		Description: test matmul.
		Expectation: the result is correct
		"""
		prof_flag = bool(int(prof_flag_str))
		context.set_context(device_target="Ascend", jit_config={"jit_level": "O0", "infer_boost": "on"})
		profiler = Profiler(start_profile=False, output_path="profiler")
		profiler.start()
		quant_linear_sparse_net(1024, 4096, 3072, profiling=prof_flag, net_phase="prefill")
		quant_linear_sparse_net(1024, 2048, 4096, profiling=prof_flag, net_phase="prefill")
		quant_linear_sparse_net(1024, 4096, 16512, profiling=prof_flag, net_phase="prefill")
		profiler.stop()
		profiler.analyse()


if __name__ == "__main__":
		context.set_context(device_target="Ascend", jit_config={"jit_level": "O0", "infer_boost": "on"})
		profiler = Profiler(start_profile=False, output_path="profiler")
		profiler.start()
		m = int(sys.argv[1])
		k = int(sys.argv[2])
		n = int(sys.argv[3])
		prof_flag = bool(int(sys.argv[4]))
		quant_linear_sparse_net(m, k, n, profiling=prof_flag, net_phase="prefill")
		profiler.stop()
		profiler.analyse()
