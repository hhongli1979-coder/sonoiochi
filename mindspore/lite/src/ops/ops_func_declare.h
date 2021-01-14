/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_SRC_OPS_OPS_FUNC_DECLARE_H_
#define MINDSPORE_LITE_SRC_OPS_OPS_FUNC_DECLARE_H_

#ifdef PRIMITIVE_WRITEABLE
#include "schema/inner/model_generated.h"
#include "c_ops/abs.h"
#include "c_ops/adam.h"
#include "c_ops/add.h"
#include "c_ops/adder.h"
#include "c_ops/addn.h"
#include "c_ops/all.h"
#include "c_ops/apply_momentum.h"
#include "c_ops/arg_max.h"
#include "c_ops/arg_min.h"
#include "c_ops/asin.h"
#include "c_ops/assert.h"
#include "c_ops/assign.h"
#include "c_ops/assign_add.h"
#include "c_ops/atan.h"
#include "c_ops/audio_spectrogram.h"
#include "c_ops/avg_pool.h"
#include "c_ops/batch_norm.h"
#include "c_ops/batch_to_space.h"
#include "c_ops/batch_to_space_nd.h"
#include "c_ops/bias_add.h"
#include "c_ops/binary_cross_entropy.h"
#include "c_ops/black_box.h"
#include "c_ops/broadcast_to.h"
#include "c_ops/broadcast.h"
#include "c_ops/cast.h"
#include "c_ops/ceil.h"
#include "c_ops/clip.h"
#include "c_ops/custom.h"
#include "c_ops/custom_normalize.h"
#include "c_ops/custom_predict.h"
#include "c_ops/custom_extract_features.h"
#include "c_ops/concat.h"
#include "c_ops/constant.h"
#include "c_ops/constant_of_shape.h"
#include "c_ops/control_depend.h"
#include "c_ops/cos.h"
#include "c_ops/crop.h"
#include "c_ops/depth_to_space.h"
#include "c_ops/depend.h"
#include "c_ops/detection_post_process.h"
#include "c_ops/div.h"
#include "c_ops/dropout.h"
#include "c_ops/eltwise.h"
#include "c_ops/elu.h"
#include "c_ops/embedding_lookup.h"
#include "c_ops/equal.h"
#include "c_ops/expand_dims.h"
#include "c_ops/exp.h"
#include "c_ops/fake_quant_with_min_max_vars.h"
#include "c_ops/fake_quant_with_min_max_vars_per_channel.h"
#include "c_ops/fft_imag.h"
#include "c_ops/fft_real.h"
#include "c_ops/fill.h"
#include "c_ops/flatten.h"
#include "c_ops/floor.h"
#include "c_ops/floor_div.h"
#include "c_ops/floor_mod.h"
#include "c_ops/fused_batch_norm.h"
#include "c_ops/gather.h"
#include "c_ops/gather_nd.h"
#include "c_ops/greater_equal.h"
#include "c_ops/greater.h"
#include "c_ops/hashtable_lookup.h"
#include "c_ops/identity.h"
#include "c_ops/instance_norm.h"
#include "c_ops/l2_normalize.h"
#include "c_ops/layer_norm.h"
#include "c_ops/leaky_relu.h"
#include "c_ops/less.h"
#include "c_ops/less_equal.h"
#include "c_ops/log.h"
#include "c_ops/logical_and.h"
#include "c_ops/logical_not.h"
#include "c_ops/logical_or.h"
#include "c_ops/logical_xor.h"
#include "c_ops/loop.h"
#include "c_ops/lp_normalization.h"
#include "c_ops/lrn.h"
#include "c_ops/lsh_projection.h"
#include "c_ops/lstm.h"
#include "c_ops/make_tuple.h"
#include "c_ops/mat_mul.h"
#include "c_ops/matrix_diag.h"
#include "c_ops/max_pool.h"
#include "c_ops/maximum.h"
#include "c_ops/merge.h"
#include "c_ops/mfcc.h"
#include "c_ops/minimum.h"
#include "c_ops/mod.h"
#include "c_ops/mul.h"
#include "c_ops/neg.h"
#include "c_ops/net_output.h"
#include "c_ops/non_max_suppression.h"
#include "c_ops/not_equal.h"
#include "c_ops/one_hot.h"
#include "c_ops/ones_like.h"
#include "c_ops/pad.h"
#include "c_ops/permute.h"
#include "c_ops/power.h"
#include "c_ops/prelu.h"
#include "c_ops/prior_box.h"
#include "c_ops/proposal.h"
#include "c_ops/quantd_type_cast.h"
#include "c_ops/range.h"
#include "c_ops/rank.h"
#include "c_ops/real_div.h"
#include "c_ops/reciprocal.h"
#include "c_ops/reduce.h"
#include "c_ops/relu6.h"
#include "c_ops/reshape.h"
#include "c_ops/resize.h"
#include "c_ops/return.h"
#include "c_ops/reverse_sequence.h"
#include "c_ops/reverse_v2.h"
#include "c_ops/rfft.h"
#include "c_ops/roi_pooling.h"
#include "c_ops/round.h"
#include "c_ops/rsqrt.h"
#include "c_ops/scale.h"
#include "c_ops/scatter_nd.h"
#include "c_ops/select.h"
#include "c_ops/sgd.h"
#include "c_ops/shape.h"
#include "c_ops/sigmoid.h"
#include "c_ops/sigmoid_cross_entropy_with_logits.h"
#include "c_ops/sin.h"
#include "c_ops/skip_gram.h"
#include "c_ops/smooth_l1_loss.h"
#include "c_ops/softmax.h"
#include "c_ops/softmax_cross_entropy_with_logits.h"
#include "c_ops/space_to_batch.h"
#include "c_ops/space_to_batch_nd.h"
#include "c_ops/space_to_depth.h"
#include "c_ops/sparse_softmax_cross_entropy.h"
#include "c_ops/sparse_to_dense.h"
#include "c_ops/split.h"
#include "c_ops/square.h"
#include "c_ops/squeeze.h"
#include "c_ops/sqrt.h"
#include "c_ops/squared_difference.h"
#include "c_ops/stack.h"
#include "c_ops/strided_slice.h"
#include "c_ops/sub.h"
#include "c_ops/switch.h"
#include "c_ops/tan.h"
#include "c_ops/tanh.h"
#include "c_ops/tensor_list_from_tensor.h"
#include "c_ops/tensor_list_get_item.h"
#include "c_ops/tensor_list_reserve.h"
#include "c_ops/tensor_list_set_item.h"
#include "c_ops/tensor_list_stack.h"
#include "c_ops/tile.h"
#include "c_ops/transpose.h"
#include "c_ops/tuple_get_item.h"
#include "c_ops/unique.h"
#include "c_ops/unpack.h"
#include "c_ops/unsqueeze.h"
#include "c_ops/unsorted_segment_sum.h"
#include "c_ops/where.h"
#include "c_ops/while.h"
#include "c_ops/zeros_like.h"
#include "c_ops/grad/activation_grad.h"
#include "c_ops/grad/add_grad.h"
#include "c_ops/grad/bias_grad.h"
#include "c_ops/grad/binary_cross_entropy_grad.h"
#include "c_ops/grad/bn_grad.h"
#include "c_ops/grad/de_conv2d_grad_filter.h"
#include "c_ops/grad/div_grad.h"
#include "c_ops/grad/dropout_grad.h"
#include "c_ops/grad/flatten_grad.h"
#include "c_ops/grad/group_conv2d_grad_input.h"
#include "c_ops/grad/log_grad.h"
#include "c_ops/grad/maximum_grad.h"
#include "c_ops/grad/minimum_grad.h"
#include "c_ops/grad/mul_grad.h"
#include "c_ops/grad/neg_grad.h"
#include "c_ops/grad/pooling_grad.h"
#include "c_ops/grad/power_grad.h"
#include "c_ops/grad/sigmoid_cross_entropy_with_logits_grad.h"
#include "c_ops/grad/smooth_l1_loss_grad.h"
#include "c_ops/grad/sub_grad.h"
#include "c_ops/fusion/activation.h"
#include "c_ops/fusion/add_fusion.h"
#include "c_ops/fusion/adder_fusion.h"
#include "c_ops/fusion/arg_max_fusion.h"
#include "c_ops/fusion/arg_min_fusion.h"
#include "c_ops/fusion/avg_pool_fusion.h"
#include "c_ops/fusion/conv2d_backprop_filter_fusion.h"
#include "c_ops/fusion/conv2d_backprop_input_fusion.h"
#include "c_ops/fusion/conv2d_fusion.h"
#include "c_ops/fusion/conv2d_transpose_fusion.h"
#include "c_ops/fusion/div_fusion.h"
#include "c_ops/fusion/embedding_lookup_fusion.h"
#include "c_ops/fusion/exp_fusion.h"
#include "c_ops/fusion/full_connection.h"
#include "c_ops/fusion/l2_normalize_fusion.h"
#include "c_ops/fusion/layer_norm_fusion.h"
#include "c_ops/fusion/max_pool_fusion.h"
#include "c_ops/fusion/mul_fusion.h"
#include "c_ops/fusion/pad_fusion.h"
#include "c_ops/fusion/partial_fusion.h"
#include "c_ops/fusion/prelu_fusion.h"
#include "c_ops/fusion/reduce_fusion.h"
#include "c_ops/fusion/scale_fusion.h"
#include "c_ops/fusion/slice_fusion.h"
#include "c_ops/fusion/sub_fusion.h"
#include "c_ops/fusion/tile_fusion.h"
#include "c_ops/fusion/topk_fusion.h"

#define FUNC_MSOP2SCHEMAOP_DECLARE(OP)                                   \
  namespace mindspore::lite::ops {                                       \
  mindspore::schema::PrimitiveT *MSOp2SchemaOp(const mindspore::OP *op); \
  }
#else
#define FUNC_MSOP2SCHEMAOP_DECLARE(OP)
#endif

#ifdef PRIMITIVE_WRITEABLE
FUNC_MSOP2SCHEMAOP_DECLARE(Abs);
FUNC_MSOP2SCHEMAOP_DECLARE(Activation);
FUNC_MSOP2SCHEMAOP_DECLARE(ActivationGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Adam);
FUNC_MSOP2SCHEMAOP_DECLARE(AddFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(AdderFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(AddGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(AddN);
FUNC_MSOP2SCHEMAOP_DECLARE(All);
FUNC_MSOP2SCHEMAOP_DECLARE(ApplyMomentum);
FUNC_MSOP2SCHEMAOP_DECLARE(ArgMax);
FUNC_MSOP2SCHEMAOP_DECLARE(ArgMaxFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(ArgMin);
FUNC_MSOP2SCHEMAOP_DECLARE(ArgMinFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Asin);
FUNC_MSOP2SCHEMAOP_DECLARE(Assert);
FUNC_MSOP2SCHEMAOP_DECLARE(Assign);
FUNC_MSOP2SCHEMAOP_DECLARE(AssignAdd);
FUNC_MSOP2SCHEMAOP_DECLARE(Atan);
FUNC_MSOP2SCHEMAOP_DECLARE(AudioSpectrogram);
FUNC_MSOP2SCHEMAOP_DECLARE(AvgPoolFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(BatchNorm);
FUNC_MSOP2SCHEMAOP_DECLARE(BatchToSpace);
FUNC_MSOP2SCHEMAOP_DECLARE(BatchToSpaceND);
FUNC_MSOP2SCHEMAOP_DECLARE(BiasAdd);
FUNC_MSOP2SCHEMAOP_DECLARE(BiasGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(BinaryCrossEntropy);
// FUNC_MSOP2SCHEMAOP_DECLARE(BinaryCrossEntropyGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(BNGrad);
// FUNC_MSOP2SCHEMAOP_DECLARE(Broadcast);
FUNC_MSOP2SCHEMAOP_DECLARE(BroadcastTo);
FUNC_MSOP2SCHEMAOP_DECLARE(Cast);
FUNC_MSOP2SCHEMAOP_DECLARE(Ceil);
FUNC_MSOP2SCHEMAOP_DECLARE(Clip);
FUNC_MSOP2SCHEMAOP_DECLARE(Concat);
FUNC_MSOP2SCHEMAOP_DECLARE(Constant);
FUNC_MSOP2SCHEMAOP_DECLARE(ConstantOfShape);
// FUNC_MSOP2SCHEMAOP_DECLARE(ControlDepend);
FUNC_MSOP2SCHEMAOP_DECLARE(Conv2DBackpropFilterFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Conv2DBackpropInputFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Conv2DFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Conv2dTransposeFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Cos);
FUNC_MSOP2SCHEMAOP_DECLARE(Crop);
FUNC_MSOP2SCHEMAOP_DECLARE(CustomExtractFeatures);
FUNC_MSOP2SCHEMAOP_DECLARE(CustomNormalize);
FUNC_MSOP2SCHEMAOP_DECLARE(CustomPredict);
FUNC_MSOP2SCHEMAOP_DECLARE(DeConv2DGradFilter);
FUNC_MSOP2SCHEMAOP_DECLARE(Depend);
FUNC_MSOP2SCHEMAOP_DECLARE(DepthToSpace);
FUNC_MSOP2SCHEMAOP_DECLARE(DetectionPostProcess);
FUNC_MSOP2SCHEMAOP_DECLARE(DivFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(DivGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Dropout);
FUNC_MSOP2SCHEMAOP_DECLARE(DropoutGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Eltwise);
FUNC_MSOP2SCHEMAOP_DECLARE(Elu);
FUNC_MSOP2SCHEMAOP_DECLARE(EmbeddingLookupFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Equal);
FUNC_MSOP2SCHEMAOP_DECLARE(ExpFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(ExpandDims);
FUNC_MSOP2SCHEMAOP_DECLARE(FakeQuantWithMinMaxVars);
FUNC_MSOP2SCHEMAOP_DECLARE(FakeQuantWithMinMaxVarsPerChannel);
FUNC_MSOP2SCHEMAOP_DECLARE(FftImag);
FUNC_MSOP2SCHEMAOP_DECLARE(FftReal);
FUNC_MSOP2SCHEMAOP_DECLARE(Fill);
FUNC_MSOP2SCHEMAOP_DECLARE(Flatten);
FUNC_MSOP2SCHEMAOP_DECLARE(FlattenGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Floor);
FUNC_MSOP2SCHEMAOP_DECLARE(FloorDiv);
FUNC_MSOP2SCHEMAOP_DECLARE(FloorMod);
FUNC_MSOP2SCHEMAOP_DECLARE(FullConnection);
// FUNC_MSOP2SCHEMAOP_DECLARE(FusedBatchNorm);
FUNC_MSOP2SCHEMAOP_DECLARE(Gather);
FUNC_MSOP2SCHEMAOP_DECLARE(GatherNd);
FUNC_MSOP2SCHEMAOP_DECLARE(Greater);
FUNC_MSOP2SCHEMAOP_DECLARE(GreaterEqual);
FUNC_MSOP2SCHEMAOP_DECLARE(GroupConv2DGradInput);
FUNC_MSOP2SCHEMAOP_DECLARE(HashtableLookup);
FUNC_MSOP2SCHEMAOP_DECLARE(Identity);
FUNC_MSOP2SCHEMAOP_DECLARE(InstanceNorm);
FUNC_MSOP2SCHEMAOP_DECLARE(LayerNormFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(LeakyRelu);
FUNC_MSOP2SCHEMAOP_DECLARE(Less);
FUNC_MSOP2SCHEMAOP_DECLARE(LessEqual);
FUNC_MSOP2SCHEMAOP_DECLARE(Log);
FUNC_MSOP2SCHEMAOP_DECLARE(LogGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(LogicalAnd);
FUNC_MSOP2SCHEMAOP_DECLARE(LogicalNot);
FUNC_MSOP2SCHEMAOP_DECLARE(LogicalOr);
FUNC_MSOP2SCHEMAOP_DECLARE(LogicalXor);
FUNC_MSOP2SCHEMAOP_DECLARE(LpNormalization);
FUNC_MSOP2SCHEMAOP_DECLARE(Lrn);
FUNC_MSOP2SCHEMAOP_DECLARE(LshProjection);
FUNC_MSOP2SCHEMAOP_DECLARE(LSTM);
FUNC_MSOP2SCHEMAOP_DECLARE(L2NormalizeFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(MakeTuple);
FUNC_MSOP2SCHEMAOP_DECLARE(MatMul);
FUNC_MSOP2SCHEMAOP_DECLARE(Maximum);
FUNC_MSOP2SCHEMAOP_DECLARE(MaximumGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(MaxPoolFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Merge);
FUNC_MSOP2SCHEMAOP_DECLARE(Mfcc);
FUNC_MSOP2SCHEMAOP_DECLARE(Minimum);
FUNC_MSOP2SCHEMAOP_DECLARE(MinimumGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Mod);
FUNC_MSOP2SCHEMAOP_DECLARE(MulFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(MulGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Neg);
FUNC_MSOP2SCHEMAOP_DECLARE(NegGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(NotEqual);
FUNC_MSOP2SCHEMAOP_DECLARE(NonMaxSuppression);
FUNC_MSOP2SCHEMAOP_DECLARE(OneHot);
FUNC_MSOP2SCHEMAOP_DECLARE(OnesLike);
FUNC_MSOP2SCHEMAOP_DECLARE(PadFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(PartialFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(PoolingGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Power);
FUNC_MSOP2SCHEMAOP_DECLARE(PowerGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(PReLUFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(PriorBox);
FUNC_MSOP2SCHEMAOP_DECLARE(Proposal);
FUNC_MSOP2SCHEMAOP_DECLARE(Rank);
FUNC_MSOP2SCHEMAOP_DECLARE(Range);
FUNC_MSOP2SCHEMAOP_DECLARE(Rank);
FUNC_MSOP2SCHEMAOP_DECLARE(RealDiv);
FUNC_MSOP2SCHEMAOP_DECLARE(Reciprocal);
FUNC_MSOP2SCHEMAOP_DECLARE(ReduceFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Reshape);
FUNC_MSOP2SCHEMAOP_DECLARE(Resize);
FUNC_MSOP2SCHEMAOP_DECLARE(Return);
FUNC_MSOP2SCHEMAOP_DECLARE(ReverseSequence);
FUNC_MSOP2SCHEMAOP_DECLARE(ReverseV2);
FUNC_MSOP2SCHEMAOP_DECLARE(Rfft);
FUNC_MSOP2SCHEMAOP_DECLARE(ROIPooling);
FUNC_MSOP2SCHEMAOP_DECLARE(Round);
FUNC_MSOP2SCHEMAOP_DECLARE(Rsqrt);
FUNC_MSOP2SCHEMAOP_DECLARE(QuantDTypeCast);
FUNC_MSOP2SCHEMAOP_DECLARE(Scale);
FUNC_MSOP2SCHEMAOP_DECLARE(ScaleFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(ScatterNd);
FUNC_MSOP2SCHEMAOP_DECLARE(Select);
FUNC_MSOP2SCHEMAOP_DECLARE(SGD);
FUNC_MSOP2SCHEMAOP_DECLARE(Shape);
FUNC_MSOP2SCHEMAOP_DECLARE(SigmoidCrossEntropyWithLogits);
FUNC_MSOP2SCHEMAOP_DECLARE(SigmoidCrossEntropyWithLogitsGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Sin);
FUNC_MSOP2SCHEMAOP_DECLARE(SkipGram);
FUNC_MSOP2SCHEMAOP_DECLARE(SliceFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(SmoothL1Loss);
FUNC_MSOP2SCHEMAOP_DECLARE(SmoothL1LossGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Softmax);
FUNC_MSOP2SCHEMAOP_DECLARE(SoftmaxCrossEntropyWithLogits);
FUNC_MSOP2SCHEMAOP_DECLARE(SpaceToBatch);
FUNC_MSOP2SCHEMAOP_DECLARE(SpaceToBatchND);
FUNC_MSOP2SCHEMAOP_DECLARE(SpaceToDepth);
// FUNC_MSOP2SCHEMAOP_DECLARE(SparseSoftmaxCrossEntropy);
FUNC_MSOP2SCHEMAOP_DECLARE(SparseToDense);
FUNC_MSOP2SCHEMAOP_DECLARE(Split);
FUNC_MSOP2SCHEMAOP_DECLARE(Sqrt);
FUNC_MSOP2SCHEMAOP_DECLARE(Square);
FUNC_MSOP2SCHEMAOP_DECLARE(SquaredDifference);
FUNC_MSOP2SCHEMAOP_DECLARE(Squeeze);
FUNC_MSOP2SCHEMAOP_DECLARE(Stack);
FUNC_MSOP2SCHEMAOP_DECLARE(StridedSlice);
FUNC_MSOP2SCHEMAOP_DECLARE(Sub);
FUNC_MSOP2SCHEMAOP_DECLARE(SubFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(SubGrad);
FUNC_MSOP2SCHEMAOP_DECLARE(Switch);
FUNC_MSOP2SCHEMAOP_DECLARE(Tan);
// FUNC_MSOP2SCHEMAOP_DECLARE(TensorListFromTensor);
// FUNC_MSOP2SCHEMAOP_DECLARE(TensorListGetItem);
// FUNC_MSOP2SCHEMAOP_DECLARE(TensorListReserve);
// FUNC_MSOP2SCHEMAOP_DECLARE(TensorListSetItem);
// FUNC_MSOP2SCHEMAOP_DECLARE(TensorListStack);
FUNC_MSOP2SCHEMAOP_DECLARE(TileFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(TopKFusion);
FUNC_MSOP2SCHEMAOP_DECLARE(Transpose);
FUNC_MSOP2SCHEMAOP_DECLARE(TupleGetItem);
FUNC_MSOP2SCHEMAOP_DECLARE(Unique);
FUNC_MSOP2SCHEMAOP_DECLARE(Unpack);
FUNC_MSOP2SCHEMAOP_DECLARE(UnsortedSegmentSum);
FUNC_MSOP2SCHEMAOP_DECLARE(Unsqueeze);
FUNC_MSOP2SCHEMAOP_DECLARE(While);
FUNC_MSOP2SCHEMAOP_DECLARE(Where);
FUNC_MSOP2SCHEMAOP_DECLARE(ZerosLike);
#endif
#endif  // MINDSPORE_LITE_SRC_OPS_OPS_FUNC_DECLARE_H_
