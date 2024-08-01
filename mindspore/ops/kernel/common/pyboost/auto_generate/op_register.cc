/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel/common/pyboost/op_register.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/abs.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/adamw.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/add_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/add_layernorm_v2.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/add.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/addmm.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/arange.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/argmax_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/argmax_with_value.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/argmin_with_value.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/atan2_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/avg_pool2d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/avg_pool2d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/batch_mat_mul.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/batch_norm_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/batch_norm_grad_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/binary_cross_entropy_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/binary_cross_entropy.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/binary_cross_entropy_with_logits_backward.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/binary_cross_entropy_with_logits.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/bmm_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/broadcast_to.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/cast.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/ceil.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/chunk.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/clamp_scalar.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/clamp_tensor.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/col2im_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/col2im_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/concat.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/constant_pad_nd.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/contiguous.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/convolution_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/convolution.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/copy.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/cos.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/cumsum_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/custom.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/dense.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/div.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/divmod.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/dot.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/dropout_do_mask_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/dropout_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/dropout_gen_mask_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/dropout_grad_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/elu_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/elu_grad_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/elu.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/embedding_dense_backward.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/embedding.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/equal.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/erf.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/erfinv.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/exp.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/expand_dims.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/eye.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/ffn_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/fill_scalar.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/fill_tensor.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/flash_attention_score_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/flash_attention_score.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/flatten_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/floor.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/gather_d_grad_v2.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/gather_d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/gelu_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/gelu.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/generator.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/greater_equal.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/greater.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/grid_sampler_2d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/grid_sampler_2d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/grid_sampler_3d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/grid_sampler_3d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/group_norm_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/group_norm.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/identity.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/im2col_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/index_add_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/index_select.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/isclose.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/isfinite.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/layer_norm_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/layer_norm_grad_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/leaky_relu_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/leaky_relu_grad_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/less_equal.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/less.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/lin_space_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/log.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/logical_and.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/logical_not.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/logical_or.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/masked_fill.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/matmul_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/matmul.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/matrix_inverse_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/max.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/max_pool_grad_with_indices.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/max_pool_grad_with_mask.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/max_pool_with_indices.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/max_pool_with_mask.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/maximum.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/mean_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/min.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/minimum.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/mul.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/mv.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/neg.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/non_zero_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/non_zero.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/norm.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/normal_float_float.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/normal_float_tensor.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/normal_tensor_float.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/normal_tensor_tensor.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/not_equal.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/one_hot_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/ones_like_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/ones.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/pow.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/prod_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/rand_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/rand_like_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reciprocal.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reduce_all.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reduce_any.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reflection_pad_1d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reflection_pad_1d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reflection_pad_2d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reflection_pad_2d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reflection_pad_3d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reflection_pad_3d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/relu_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/relu.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/repeat_interleave_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/repeat_interleave_int.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/repeat_interleave_tensor.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/replication_pad_1d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/replication_pad_1d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/replication_pad_2d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/replication_pad_2d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/replication_pad_3d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/replication_pad_3d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reshape.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reverse_v2.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/rms_norm_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/rms_norm.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/rsqrt.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/scatter_add_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/scatter.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/searchsorted.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/select.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sigmoid_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sigmoid.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sign.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/silu_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/silu.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sin.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/slice_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/softmax_backward.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/softmax.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/softplus_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/softplus_grad_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sort_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/split_tensor.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/split_with_size.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sqrt.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/square.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/stack_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sub_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sub.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sum_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/tanh_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/tanh.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/tile.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/topk_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/transpose.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/triu.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/uniform_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/unique2.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/unique_dim.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/unstack_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_bilinear2d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_bilinear2d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_linear1d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_linear1d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_nearest1d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_nearest1d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_nearest2d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_nearest2d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_nearest3d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_nearest3d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_trilinear3d_grad.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/upsample_trilinear3d.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/view.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/zeros_like_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/zeros.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/add_rmsnorm_quant_v2.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/dynamic_quant_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/fused_infer_attention_score.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/grouped_matmul.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/moe_finalize_routing.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/quant_batch_matmul.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/quant_v2.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/weight_quant_batch_matmul.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
template <typename T>
OpFactory<T> &OpFactory<T>::Get() {
  static OpFactory<T> instance;
  return instance;
}

template <typename T>
std::shared_ptr<T> OpFactory<T>::Create(const string &device, uint32_t stream_id) {
  auto iter = op_creator_.find(device);
  if (iter == op_creator_.end()) {
    MS_LOG(EXCEPTION) << "Not found op " << typeid(T).name() << " on device " << device;
  }
  auto op = iter->second();
  op->set_stream_id(stream_id);
  return op;
}

template class OpFactory<Abs>;
template class OpFactory<AdamW>;
template class OpFactory<AddExt>;
template class OpFactory<AddLayerNormV2>;
template class OpFactory<Add>;
template class OpFactory<Addmm>;
template class OpFactory<Arange>;
template class OpFactory<ArgMaxExt>;
template class OpFactory<ArgMaxWithValue>;
template class OpFactory<ArgMinWithValue>;
template class OpFactory<Atan2Ext>;
template class OpFactory<AvgPool2DGrad>;
template class OpFactory<AvgPool2D>;
template class OpFactory<BatchMatMul>;
template class OpFactory<BatchNormExt>;
template class OpFactory<BatchNormGradExt>;
template class OpFactory<BinaryCrossEntropyGrad>;
template class OpFactory<BinaryCrossEntropy>;
template class OpFactory<BinaryCrossEntropyWithLogitsBackward>;
template class OpFactory<BCEWithLogitsLoss>;
template class OpFactory<BatchMatMulExt>;
template class OpFactory<BroadcastTo>;
template class OpFactory<Cast>;
template class OpFactory<Ceil>;
template class OpFactory<Chunk>;
template class OpFactory<ClampScalar>;
template class OpFactory<ClampTensor>;
template class OpFactory<Col2ImExt>;
template class OpFactory<Col2ImGrad>;
template class OpFactory<Concat>;
template class OpFactory<ConstantPadND>;
template class OpFactory<Contiguous>;
template class OpFactory<ConvolutionGrad>;
template class OpFactory<Convolution>;
template class OpFactory<Copy>;
template class OpFactory<Cos>;
template class OpFactory<CumsumExt>;
template class OpFactory<Custom>;
template class OpFactory<Dense>;
template class OpFactory<Div>;
template class OpFactory<DivMod>;
template class OpFactory<Dot>;
template class OpFactory<DropoutDoMaskExt>;
template class OpFactory<DropoutExt>;
template class OpFactory<DropoutGenMaskExt>;
template class OpFactory<DropoutGradExt>;
template class OpFactory<EluExt>;
template class OpFactory<EluGradExt>;
template class OpFactory<Elu>;
template class OpFactory<EmbeddingDenseBackward>;
template class OpFactory<Embedding>;
template class OpFactory<Equal>;
template class OpFactory<Erf>;
template class OpFactory<Erfinv>;
template class OpFactory<Exp>;
template class OpFactory<ExpandDims>;
template class OpFactory<Eye>;
template class OpFactory<FFNExt>;
template class OpFactory<FillScalar>;
template class OpFactory<FillTensor>;
template class OpFactory<FlashAttentionScoreGrad>;
template class OpFactory<FlashAttentionScore>;
template class OpFactory<FlattenExt>;
template class OpFactory<Floor>;
template class OpFactory<GatherDGradV2>;
template class OpFactory<GatherD>;
template class OpFactory<GeLUGrad>;
template class OpFactory<GeLU>;
template class OpFactory<Generator>;
template class OpFactory<GreaterEqual>;
template class OpFactory<Greater>;
template class OpFactory<GridSampler2DGrad>;
template class OpFactory<GridSampler2D>;
template class OpFactory<GridSampler3DGrad>;
template class OpFactory<GridSampler3D>;
template class OpFactory<GroupNormGrad>;
template class OpFactory<GroupNorm>;
template class OpFactory<Identity>;
template class OpFactory<Im2ColExt>;
template class OpFactory<IndexAddExt>;
template class OpFactory<IndexSelect>;
template class OpFactory<IsClose>;
template class OpFactory<IsFinite>;
template class OpFactory<LayerNormExt>;
template class OpFactory<LayerNormGradExt>;
template class OpFactory<LeakyReLUExt>;
template class OpFactory<LeakyReLUGradExt>;
template class OpFactory<LessEqual>;
template class OpFactory<Less>;
template class OpFactory<LinSpaceExt>;
template class OpFactory<Log>;
template class OpFactory<LogicalAnd>;
template class OpFactory<LogicalNot>;
template class OpFactory<LogicalOr>;
template class OpFactory<MaskedFill>;
template class OpFactory<MatMulExt>;
template class OpFactory<MatMul>;
template class OpFactory<MatrixInverseExt>;
template class OpFactory<Max>;
template class OpFactory<MaxPoolGradWithIndices>;
template class OpFactory<MaxPoolGradWithMask>;
template class OpFactory<MaxPoolWithIndices>;
template class OpFactory<MaxPoolWithMask>;
template class OpFactory<Maximum>;
template class OpFactory<MeanExt>;
template class OpFactory<Min>;
template class OpFactory<Minimum>;
template class OpFactory<Mul>;
template class OpFactory<Mv>;
template class OpFactory<Neg>;
template class OpFactory<NonZeroExt>;
template class OpFactory<NonZero>;
template class OpFactory<Norm>;
template class OpFactory<NormalFloatFloat>;
template class OpFactory<NormalFloatTensor>;
template class OpFactory<NormalTensorFloat>;
template class OpFactory<NormalTensorTensor>;
template class OpFactory<NotEqual>;
template class OpFactory<OneHotExt>;
template class OpFactory<OnesLikeExt>;
template class OpFactory<Ones>;
template class OpFactory<Pow>;
template class OpFactory<ProdExt>;
template class OpFactory<RandExt>;
template class OpFactory<RandLikeExt>;
template class OpFactory<Reciprocal>;
template class OpFactory<ReduceAll>;
template class OpFactory<ReduceAny>;
template class OpFactory<ReflectionPad1DGrad>;
template class OpFactory<ReflectionPad1D>;
template class OpFactory<ReflectionPad2DGrad>;
template class OpFactory<ReflectionPad2D>;
template class OpFactory<ReflectionPad3DGrad>;
template class OpFactory<ReflectionPad3D>;
template class OpFactory<ReluGrad>;
template class OpFactory<ReLU>;
template class OpFactory<RepeatInterleaveGrad>;
template class OpFactory<RepeatInterleaveInt>;
template class OpFactory<RepeatInterleaveTensor>;
template class OpFactory<ReplicationPad1DGrad>;
template class OpFactory<ReplicationPad1D>;
template class OpFactory<ReplicationPad2DGrad>;
template class OpFactory<ReplicationPad2D>;
template class OpFactory<ReplicationPad3DGrad>;
template class OpFactory<ReplicationPad3D>;
template class OpFactory<Reshape>;
template class OpFactory<ReverseV2>;
template class OpFactory<RmsNormGrad>;
template class OpFactory<RmsNorm>;
template class OpFactory<Rsqrt>;
template class OpFactory<ScatterAddExt>;
template class OpFactory<Scatter>;
template class OpFactory<SearchSorted>;
template class OpFactory<Select>;
template class OpFactory<SigmoidGrad>;
template class OpFactory<Sigmoid>;
template class OpFactory<Sign>;
template class OpFactory<SiLUGrad>;
template class OpFactory<SiLU>;
template class OpFactory<Sin>;
template class OpFactory<SliceExt>;
template class OpFactory<SoftmaxBackward>;
template class OpFactory<Softmax>;
template class OpFactory<SoftplusExt>;
template class OpFactory<SoftplusGradExt>;
template class OpFactory<SortExt>;
template class OpFactory<SplitTensor>;
template class OpFactory<SplitWithSize>;
template class OpFactory<Sqrt>;
template class OpFactory<Square>;
template class OpFactory<StackExt>;
template class OpFactory<SubExt>;
template class OpFactory<Sub>;
template class OpFactory<SumExt>;
template class OpFactory<TanhGrad>;
template class OpFactory<Tanh>;
template class OpFactory<Tile>;
template class OpFactory<TopkExt>;
template class OpFactory<Transpose>;
template class OpFactory<Triu>;
template class OpFactory<UniformExt>;
template class OpFactory<Unique2>;
template class OpFactory<UniqueDim>;
template class OpFactory<UnstackExt>;
template class OpFactory<UpsampleBilinear2DGrad>;
template class OpFactory<UpsampleBilinear2D>;
template class OpFactory<UpsampleLinear1DGrad>;
template class OpFactory<UpsampleLinear1D>;
template class OpFactory<UpsampleNearest1DGrad>;
template class OpFactory<UpsampleNearest1D>;
template class OpFactory<UpsampleNearest2DGrad>;
template class OpFactory<UpsampleNearest2D>;
template class OpFactory<UpsampleNearest3DGrad>;
template class OpFactory<UpsampleNearest3D>;
template class OpFactory<UpsampleTrilinear3DGrad>;
template class OpFactory<UpsampleTrilinear3D>;
template class OpFactory<View>;
template class OpFactory<ZerosLikeExt>;
template class OpFactory<Zeros>;
template class OpFactory<AddRmsNormQuantV2>;
template class OpFactory<DynamicQuantExt>;
template class OpFactory<FusedInferAttentionScore>;
template class OpFactory<GroupedMatmul>;
template class OpFactory<MoeFinalizeRouting>;
template class OpFactory<QuantBatchMatmul>;
template class OpFactory<QuantV2>;
template class OpFactory<WeightQuantBatchMatmul>;
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
