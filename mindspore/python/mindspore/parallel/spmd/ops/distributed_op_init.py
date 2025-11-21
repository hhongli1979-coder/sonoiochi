# Copyright 2025 Huawei Technologies Co., Ltd

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

from mindspore.parallel.spmd.ops.parallel_split import SplitDistributedOp, SplitWithSizeDistributedOp
from mindspore.parallel.spmd.ops.parallel_transpose import TransposeDistributedOp
from mindspore.parallel.spmd.ops.parallel_matmul import MatMulExtDistributedOp, MatMulDistributedOp, BatchMatMulExtDistributedOp, BatchMatMulDistributedOp
from mindspore.parallel.spmd.ops.parallel_reshape import ReshapeDistributedOp
from mindspore.parallel.spmd.ops.parallel_activation_with_axis import ActivationWithAxisDistributedOp
from mindspore.parallel.spmd.ops.parallel_topk import TopKDistributedOp
from mindspore.parallel.spmd.ops.parallel_slice import SliceDistributedOp
from mindspore.parallel.spmd.ops.parallel_norm import NormDistributedOp
from mindspore.parallel.spmd.ops.parallel_concat import ConcatDistributedOp
from mindspore.parallel.spmd.ops.parallel_argmax_with_value_ops import ArgMaxWithValueDistributedOp
from mindspore.parallel.spmd.ops.parallel_gather import IndexSelectDistributedOp, GatherDistributedOp
from mindspore.parallel.spmd.ops.parallel_arithmetic import ArithmeticDistributedOp
from mindspore.parallel.spmd.ops.parallel_reduce import SumExtDistributedOp, MeanExtDistributedOp
from mindspore.parallel.spmd.ops.parallel_elementwise import ElementWiseDistributedOp
from mindspore.parallel.spmd.ops.parallel_embedding import EmbeddingDistributedOp

_split_dist_op = SplitDistributedOp('Split')
_split_dist_op = SplitDistributedOp('SplitTensor')
_split_dist_op = SplitWithSizeDistributedOp('SplitWithSize')
_transpose_dist_op = TransposeDistributedOp('Transpose')
_matmul_ext_dist_op = MatMulExtDistributedOp('MatMulExt')
_matmul_dist_op = MatMulDistributedOp('MatMul')
_batch_matmul_ext_dist_op = BatchMatMulExtDistributedOp('BatchMatMulExt')
_batch_matmul_dist_op = BatchMatMulDistributedOp('BatchMatMul')
_reshape_dist_op = ReshapeDistributedOp('Reshape')
_softmax_dist_op = ActivationWithAxisDistributedOp('Softmax')
_swiglu_dist_op = ActivationWithAxisDistributedOp('Swiglu')
_topk_ext_dist_op = TopKDistributedOp('TopkExt')
_slice_dist_op = SliceDistributedOp('Slice')
_rms_norm_dist_op = NormDistributedOp('RmsNorm')
_concat_dist_op = ConcatDistributedOp('Concat')
_argmax_with_value_dist_op = ArgMaxWithValueDistributedOp('ArgMaxWithValue')
_index_select_dist_op = IndexSelectDistributedOp('IndexSelect')
_gather_dist_op = GatherDistributedOp('GatherD')
_add_dist_op = ArithmeticDistributedOp('Add')
_add_ext_dist_op = ArithmeticDistributedOp('AddExt')
_sub_ext_dist_op = ArithmeticDistributedOp('SubExt')
_sub_dist_op = ArithmeticDistributedOp('Sub')
_mul_dist_op = ArithmeticDistributedOp('Mul')
_div_dist_op = ArithmeticDistributedOp('Div')
_sum_ext_dist_op = SumExtDistributedOp('SumExt')
_mean_ext_dist_op = MeanExtDistributedOp('MeanExt')
_relu_dist_op = ElementWiseDistributedOp('ReLU')
_floor_div_dist_op = ElementWiseDistributedOp('FloorDiv')
_real_div_dist_op = ElementWiseDistributedOp('RealDiv')
_add_scalar_dist_op = ElementWiseDistributedOp('AddScalar')
_sub_scalar_dist_op = ElementWiseDistributedOp('SubScalar')
_sigmoid_dist_op = ElementWiseDistributedOp('Sigmoid')
_silu_dist_op = ElementWiseDistributedOp('Silu')
_cos_dist_op = ElementWiseDistributedOp('Cos')
_sin_dist_op = ElementWiseDistributedOp('Sin')
_log_dist_op = ElementWiseDistributedOp('Log')
_neg_dist_op = ElementWiseDistributedOp('Neg')
_exp_dist_op = ElementWiseDistributedOp('Exp')
_not_equal_dist_op = ElementWiseDistributedOp('NotEqual')
_cast_dist_op = ElementWiseDistributedOp('Cast')
_contiguous_dist_op = ElementWiseDistributedOp('Contiguous')
_tile_dist_op = ElementWiseDistributedOp('Tile')
_embedding_dist_op = EmbeddingDistributedOp('Embedding')
