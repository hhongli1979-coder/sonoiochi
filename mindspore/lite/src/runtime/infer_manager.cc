/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "src/runtime/infer_manager.h"
#include "src/common/tensor_util.h"
#include "schema/model_generated.h"

#include "nnacl/infer/common_infer.h"
#include "nnacl/infer/adam_infer.h"
#include "nnacl/infer/addn_infer.h"
#include "nnacl/infer/apply_momentum_infer.h"
#include "nnacl/infer/argmax_infer.h"
#include "nnacl/infer/argmin_infer.h"
#include "nnacl/infer/arithmetic_compare_infer.h"
#include "nnacl/infer/arithmetic_grad_infer.h"
#include "nnacl/infer/arithmetic_infer.h"
#include "nnacl/infer/assign_add_infer.h"
#include "nnacl/infer/assign_infer.h"
#include "nnacl/infer/audio_spectrogram_infer.h"
#include "nnacl/infer/batch_to_space_infer.h"
#include "nnacl/infer/bias_grad_infer.h"
#include "nnacl/infer/binary_cross_entropy_infer.h"
#include "nnacl/infer/bn_grad_infer.h"
#include "nnacl/infer/broadcast_to_infer.h"
#include "nnacl/infer/cast_infer.h"
#include "nnacl/infer/concat_infer.h"
#include "nnacl/infer/constant_of_shape_infer.h"
#include "nnacl/infer/conv2d_grad_filter_infer.h"
#include "nnacl/infer/conv2d_grad_input_infer.h"
#include "nnacl/infer/conv2d_infer.h"
#include "nnacl/infer/crop_infer.h"
#include "nnacl/infer/custom_extract_features_infer.h"
#include "nnacl/infer/custom_normalize_infer.h"
#include "nnacl/infer/custom_predict_infer.h"
#include "nnacl/infer/deconv2d_infer.h"
#include "nnacl/infer/dedepthwise_conv2d_infer.h"
#include "nnacl/infer/depth_to_space_infer.h"
#include "nnacl/infer/depthwise_conv2d_infer.h"
#include "nnacl/infer/detection_post_process_infer.h"
#include "nnacl/infer/dropout_grad_infer.h"
#include "nnacl/infer/embedding_lookup_infer.h"
#include "nnacl/infer/expand_dims_infer.h"
#include "nnacl/infer/fft_imag_infer.h"
#include "nnacl/infer/fft_real_infer.h"
#include "nnacl/infer/fill_infer.h"
#include "nnacl/infer/flatten_grad_infer.h"
#include "nnacl/infer/flatten_infer.h"
#include "nnacl/infer/full_connection_infer.h"
#include "nnacl/infer/fused_batchnorm_infer.h"
#include "nnacl/infer/gather_infer.h"
#include "nnacl/infer/gather_nd_infer.h"
#include "nnacl/infer/group_conv2d_grad_input_infer.h"
#include "nnacl/infer/hashtable_lookup_infer.h"
#include "nnacl/infer/layer_norm_infer.h"
#include "nnacl/infer/lsh_projection_infer.h"
#include "nnacl/infer/lstm_infer.h"
#include "nnacl/infer/matmul_infer.h"
#include "nnacl/infer/maximum_grad_infer.h"
#include "nnacl/infer/mean_infer.h"
#include "nnacl/infer/mfcc_infer.h"
#include "nnacl/infer/nchw2nhwc_infer.h"
#include "nnacl/infer/nhwc2nchw_infer.h"
#include "nnacl/infer/non_max_suppression_infer.h"
#include "nnacl/infer/one_hot_infer.h"
#include "nnacl/infer/pad_infer.h"
#include "nnacl/infer/pooling_grad_infer.h"
#include "nnacl/infer/pooling_infer.h"
#include "nnacl/infer/power_infer.h"
#include "nnacl/infer/quant_dtype_cast_infer.h"
#include "nnacl/infer/range_infer.h"
#include "nnacl/infer/rank_infer.h"
#include "nnacl/infer/reduce_infer.h"
#include "nnacl/infer/reshape_infer.h"
#include "nnacl/infer/resize_infer.h"
#include "nnacl/infer/rfft_infer.h"
#include "nnacl/infer/roi_pooling_infer.h"
#include "nnacl/infer/scatter_nd_infer.h"
#include "nnacl/infer/sgd_infer.h"
#include "nnacl/infer/shape_infer.h"
#include "nnacl/infer/skip_gram_infer.h"
#include "nnacl/infer/slice_infer.h"
#include "nnacl/infer/softmax_cross_entropy_infer.h"
#include "nnacl/infer/softmax_infer.h"
#include "nnacl/infer/space_to_batch_infer.h"
#include "nnacl/infer/space_to_batch_nd_infer.h"
#include "nnacl/infer/space_to_depth_infer.h"
#include "nnacl/infer/sparse_to_dense_infer.h"
#include "nnacl/infer/split_infer.h"
#include "nnacl/infer/squeeze_infer.h"
#include "nnacl/infer/stack_infer.h"
#include "nnacl/infer/strided_slice_infer.h"
#include "nnacl/infer/tile_infer.h"
#include "nnacl/infer/topk_infer.h"
#include "nnacl/infer/transpose_infer.h"
#include "nnacl/infer/unique_infer.h"
#include "nnacl/infer/unsorted_segment_sum_infer.h"
#include "nnacl/infer/unsqueeze_infer.h"
#include "nnacl/infer/unstack_infer.h"
#include "nnacl/infer/where_infer.h"
#include "nnacl/infer/while_infer.h"
#include "include/errorcode.h"
#include "nnacl/errorcode.h"

#include "src/tensorlist.h"
#include "nnacl/infer/tensorlist_reserve_infer.h"
#include "nnacl/infer/tensorlist_getitem_infer.h"
#include "nnacl/infer/tensorlist_fromtensor_infer.h"
#include "nnacl/infer/tensorlist_setitem_infer.h"
#include "nnacl/infer/tensorlist_stack_infer.h"
#include "nnacl/infer/partial_infer.h"
#include "nnacl/infer/merge_infer.h"
#include "nnacl/infer/switch_infer.h"
#include "nnacl/infer/assert_op_infer.h"
#include "nnacl/infer/sparse_softmax_cross_entropy_infer.h"
#include "nnacl/infer/dropout_infer.h"
#include "nnacl/infer/prior_box_infer.h"

namespace mindspore {
namespace lite {

void Tensor2TensorC(Tensor *src, TensorC *dst) {
  dst->format_ = src->format();
  dst->data_ = src->MutableData();
  dst->data_type_ = src->data_type();
  dst->shape_size_ = src->shape().size();
  for (size_t i = 0; i < dst->shape_size_; i++) {
    dst->shape_[i] = src->shape().at(i);
  }
}

void TensorC2Tensor(TensorC *src, Tensor *dst) {
  dst->set_format(static_cast<schema::Format>(src->format_));
  dst->set_data(src->data_);
  dst->set_data_type(static_cast<TypeId>(src->data_type_));
  dst->set_shape(std::vector<int>(src->shape_, src->shape_ + src->shape_size_));
}

void TensorList2TensorListC(TensorList *src, TensorListC *dst) {
  dst->data_type_ = static_cast<TypeIdC>(src->data_type());
  dst->format_ = src->format();
  dst->element_num_ = src->shape().at(0);

  for (size_t i = 0; i < dst->element_num_; i++) {
    Tensor2TensorC(src->tensors().at(i), dst->tensors_[i]);  // note: use pushback?
  }

  dst->tensors_data_type_ = static_cast<TypeIdC>(src->tensors_data_type());
  dst->element_shape_size_ = src->element_shape().size();
  for (size_t i = 0; i < dst->element_shape_size_; i++) {
    dst->element_shape_[i] = src->element_shape().at(i);
  }
  dst->max_elements_num_ = src->max_elements_num();
}

void TensorListC2TensorList(TensorListC *src, TensorList *dst) {
  dst->set_data_type(static_cast<TypeId>(src->data_type_));
  dst->set_format(static_cast<schema::Format>(src->format_));
  dst->set_shape(std::vector<int>(1, src->element_num_));

  // Set Tensors
  for (size_t i = 0; i < src->element_num_; i++) {
    Tensor *tmp = new Tensor;
    TensorC2Tensor(src->tensors_[i], tmp);
    dst->SetTensor(i, tmp);
  }

  dst->set_tensors_data_type(static_cast<TypeId>(src->tensors_data_type_));
  dst->set_element_shape(std::vector<int>(src->element_shape_, src->element_shape_ + src->element_shape_size_));
  dst->set_max_elements_num(src->max_elements_num_);
}

int KernelInferShape(const std::vector<lite::Tensor *> &inputs, std::vector<lite::Tensor *> *outputs,
                     OpParameter *parameter, InferShape infer_shape_func) {
  std::vector<TensorC *> in_tensors;
  std::vector<TensorC *> out_tensors;

  int ret = 0;
  if (parameter->type_ == mindspore::schema::PrimitiveType_TensorListGetItem ||
      parameter->type_ == mindspore::schema::PrimitiveType_TensorListStack ||
      parameter->type_ == mindspore::schema::PrimitiveType_TensorListSetItem) {
    // Tensor ->TensorList -> TensorListC -> TensorC
    TensorList *tmp0 = reinterpret_cast<TensorList *>(inputs[0]);
    TensorListC *tmp1 = reinterpret_cast<TensorListC *>(malloc(sizeof(TensorListC)));
    TensorList2TensorListC(tmp0, tmp1);
    in_tensors.push_back(reinterpret_cast<TensorC *>(tmp1));  // in_tensors[0]
    for (size_t i = 1; i < inputs.size(); i++) {
      TensorC *tmp2 = reinterpret_cast<TensorC *>(malloc(sizeof(TensorC)));
      if (tmp2 == nullptr) {
        ret = RET_NULL_PTR;
        break;
      }
      Tensor2TensorC(inputs[i], tmp2);
      in_tensors.push_back(tmp2);
    }
  } else {
    ret = InputTensor2TensorC(inputs, &in_tensors);
  }
  if (ret != RET_OK) {
    FreeAllTensorC(&in_tensors);
    return RET_ERROR;
  }

  if (parameter->type_ == mindspore::schema::PrimitiveType_TensorListFromTensor ||
      parameter->type_ == mindspore::schema::PrimitiveType_TensorListReserve ||
      parameter->type_ == mindspore::schema::PrimitiveType_TensorListSetItem) {
    // TensorListC ->TensorC
    TensorListC *tmp0 = reinterpret_cast<TensorListC *>(malloc(sizeof(TensorListC)));  // note: malloc or new ?
    if (tmp0 == nullptr) {
      ret = RET_ERROR;
    } else {
      out_tensors.push_back(reinterpret_cast<TensorC *const>(tmp0));
    }
  } else {
    ret = OutputTensor2TensorC(*outputs, &out_tensors);
  }

  if (ret != RET_OK) {
    FreeAllTensorC(&in_tensors);
    FreeAllTensorC(&out_tensors);
    return RET_ERROR;
  }
  ret = infer_shape_func(static_cast<TensorC **>(in_tensors.data()), in_tensors.size(), out_tensors.data(),
                         out_tensors.size(), parameter);

  if (parameter->type_ == mindspore::schema::PrimitiveType_TensorListFromTensor ||
      parameter->type_ == mindspore::schema::PrimitiveType_TensorListReserve ||
      parameter->type_ == mindspore::schema::PrimitiveType_TensorListSetItem) {
    // TensorC -> TensorListC -> TensorList -> Tensor
    TensorListC *tmp0 = reinterpret_cast<TensorListC *>(out_tensors[0]);
    TensorList *tmp1 = reinterpret_cast<TensorList *>(outputs->at(0));
    TensorListC2TensorList(tmp0, tmp1);  // note: outputs->at(0) need to be reinterprete_cast ?
    /*TensorList *tmp1 = new TensorList;
    TensorListC2TensorList(tmp1, tmp0);
    outputs->clear();
    outputs->push_back(reinterpret_cast<lite::Tensor *>(tmp1)); //outputs[0] */
  } else {
    TensorC2LiteTensor(out_tensors, outputs);
  }

  FreeAllTensorC(&in_tensors);
  FreeAllTensorC(&out_tensors);
  if (ret == NNACL_INFER_INVALID) {
    return RET_INFER_INVALID;
  } else if (ret != NNACL_OK) {
    return RET_INFER_ERR;
  }
  return RET_OK;
}

static RegistryInferShape g_TopkInferShape(mindspore::schema::PrimitiveType_TopKFusion, SCHEMA_CUR, TopKInferShape);
static RegistryInferShape g_PoolingInferShape(mindspore::schema::PrimitiveType_Pooling, SCHEMA_CUR, PoolingInferShape);
static RegistryInferShape g_DetectionPostProcessInferShape(mindspore::schema::PrimitiveType_DetectionPostProcess,
                                                           SCHEMA_CUR, DetectionPostProcessInferShape);
static RegistryInferShape g_SpaceToBatchNdInferShape(mindspore::schema::PrimitiveType_SpaceToBatchND, SCHEMA_CUR,
                                                     SpaceToBatchNdInferShape);
static RegistryInferShape g_ScatterNdInferShape(mindspore::schema::PrimitiveType_ScatterNd, SCHEMA_CUR,
                                                ScatterNdInferShape);
static RegistryInferShape g_FftRealInferShape(mindspore::schema::PrimitiveType_FftReal, SCHEMA_CUR, FftRealInferShape);
static RegistryInferShape g_SpaceToBatchInferShape(mindspore::schema::PrimitiveType_SpaceToBatch, SCHEMA_CUR,
                                                   SpaceToBatchInferShape);
static RegistryInferShape g_CustomPredictInferShape(mindspore::schema::PrimitiveType_CustomPredict, SCHEMA_CUR,
                                                    CustomPredictInferShape);
static RegistryInferShape g_Conv2dInferShape(mindspore::schema::PrimitiveType_Conv2DFusion, SCHEMA_CUR,
                                             Conv2dInferShape);
static RegistryInferShape g_Deconv2dInferShape(mindspore::schema::PrimitiveType_Conv2dTransposeFusion, SCHEMA_CUR,
                                               Deconv2dInferShape);
// static RegistryInferShape g_DedepthwiseConv2dInferShape(mindspore::schema::PrimitiveType_DeDepthwiseConv2D,
// SCHEMA_CUR,
//                                                        DeDepthwiseConv2DInferShape);
// static RegistryInferShape g_DepthwiseConv2dInferShape(mindspore::schema::PrimitiveType_DepthwiseConv2D, SCHEMA_CUR,
//                                                      DepthwiseConv2dInferShape);

// static RegistryInferShape g_ArithmeticInferShape(mindspore::schema::PrimitiveType_Arithmetic, SCHEMA_CUR,
// ArithmeticInferShape);
static RegistryInferShape g_SquaredDifferenceInferShape(mindspore::schema::PrimitiveType_SquaredDifference, SCHEMA_CUR,
                                                        ArithmeticInferShape);
static RegistryInferShape g_AddInferShape(mindspore::schema::PrimitiveType_AddFusion, SCHEMA_CUR, ArithmeticInferShape);
static RegistryInferShape g_SubInferShape(mindspore::schema::PrimitiveType_SubFusion, SCHEMA_CUR, ArithmeticInferShape);
static RegistryInferShape g_DivInferShape(mindspore::schema::PrimitiveType_DivFusion, SCHEMA_CUR, ArithmeticInferShape);
static RegistryInferShape g_MulInferShape(mindspore::schema::PrimitiveType_MulFusion, SCHEMA_CUR, ArithmeticInferShape);
static RegistryInferShape g_FloorDivInferShape(mindspore::schema::PrimitiveType_FloorDiv, SCHEMA_CUR,
                                               ArithmeticInferShape);
static RegistryInferShape g_RealDivInferShape(mindspore::schema::PrimitiveType_RealDiv, SCHEMA_CUR,
                                              ArithmeticInferShape);
static RegistryInferShape g_LogicalOrInferShape(mindspore::schema::PrimitiveType_LogicalOr, SCHEMA_CUR,
                                                ArithmeticInferShape);
static RegistryInferShape g_LogicalAndInferShape(mindspore::schema::PrimitiveType_LogicalAnd, SCHEMA_CUR,
                                                 ArithmeticInferShape);
static RegistryInferShape g_MinuimumInferShape(mindspore::schema::PrimitiveType_Minimum, SCHEMA_CUR,
                                               ArithmeticInferShape);
static RegistryInferShape g_MaximumInferShape(mindspore::schema::PrimitiveType_Maximum, SCHEMA_CUR,
                                              ArithmeticInferShape);
static RegistryInferShape g_FloorModInferShape(mindspore::schema::PrimitiveType_FloorMod, SCHEMA_CUR,
                                               ArithmeticInferShape);
static RegistryInferShape g_EltwiseInferShape(mindspore::schema::PrimitiveType_Eltwise, SCHEMA_CUR,
                                              ArithmeticInferShape);

static RegistryInferShape g_SpaceToDepthInferShape(mindspore::schema::PrimitiveType_SpaceToDepth, SCHEMA_CUR,
                                                   SpaceToDepthInferShape);
static RegistryInferShape g_Conv2dGradFilterInferShape(mindspore::schema::PrimitiveType_Conv2DBackpropFilterFusion,
                                                       SCHEMA_CUR, Conv2dGradFilterInferShape);
static RegistryInferShape g_PadInferShape(mindspore::schema::PrimitiveType_Pad, SCHEMA_CUR, PadInferShape);
static RegistryInferShape g_ApplyMomentumInferShape(mindspore::schema::PrimitiveType_ApplyMomentum, SCHEMA_CUR,
                                                    ApplyMomentumInferShape);
static RegistryInferShape g_GatherInferShape(mindspore::schema::PrimitiveType_Gather, SCHEMA_CUR, GatherInferShape);
static RegistryInferShape g_SkipGramInferShape(mindspore::schema::PrimitiveType_SkipGram, SCHEMA_CUR,
                                               SkipGramInferShape);
static RegistryInferShape g_StridedSliceInferShape(mindspore::schema::PrimitiveType_StridedSlice, SCHEMA_CUR,
                                                   StridedSliceInferShape);
static RegistryInferShape g_StackInferShape(mindspore::schema::PrimitiveType_Stack, SCHEMA_CUR, StackInferShape);

// note: this will be added
// static RegistryInferShape g_ArithmeticGradInferShape(mindspore::schema::PrimitiveType_ArithmeticGrad, SCHEMA_CUR,
// ArithmeticGradInferShape);

static RegistryInferShape g_AssignInferShape(mindspore::schema::PrimitiveType_Assign, SCHEMA_CUR, AssignInferShape);
static RegistryInferShape g_BnGradInferShape(mindspore::schema::PrimitiveType_BNGrad, SCHEMA_CUR, BnGradInferShape);
static RegistryInferShape g_SplitInferShape(mindspore::schema::PrimitiveType_Split, SCHEMA_CUR, SplitInferShape);
static RegistryInferShape g_HashtableLookupInferShape(mindspore::schema::PrimitiveType_HashtableLookup, SCHEMA_CUR,
                                                      HashtableLoopupInferShape);
static RegistryInferShape g_FillInferShape(mindspore::schema::PrimitiveType_Fill, SCHEMA_CUR, FillInferShape);
static RegistryInferShape g_MatmulInferShape(mindspore::schema::PrimitiveType_MatMul, SCHEMA_CUR, MatmulInferShape);
static RegistryInferShape g_BatchToSpaceInferShape(mindspore::schema::PrimitiveType_BatchToSpace, SCHEMA_CUR,
                                                   BatchToSpaceInferShape);
static RegistryInferShape g_RankInferShape(mindspore::schema::PrimitiveType_Rank, SCHEMA_CUR, RankInferShape);
static RegistryInferShape g_FlattenGradInferShape(mindspore::schema::PrimitiveType_FlattenGrad, SCHEMA_CUR,
                                                  FlattenGradInferShape);
static RegistryInferShape g_ConcatInferShape(mindspore::schema::PrimitiveType_Concat, SCHEMA_CUR, ConcatInferShape);
static RegistryInferShape g_SliceInferShape(mindspore::schema::PrimitiveType_Slice, SCHEMA_CUR, SliceInferShape);
static RegistryInferShape g_ExpandDimsInferShape(mindspore::schema::PrimitiveType_ExpandDims, SCHEMA_CUR,
                                                 ExpandDimsInferShape);
static RegistryInferShape g_ResizeInferShape(mindspore::schema::PrimitiveType_Resize, SCHEMA_CUR, ResizeInferShape);
static RegistryInferShape g_WhereInferShape(mindspore::schema::PrimitiveType_Where, SCHEMA_CUR, WhereInferShape);
static RegistryInferShape g_ConstantOfShapeInferShape(mindspore::schema::PrimitiveType_ConstantOfShape, SCHEMA_CUR,
                                                      ConstantOfShapeInferShape);
static RegistryInferShape g_DepthToSpaceInferShape(mindspore::schema::PrimitiveType_DepthToSpace, SCHEMA_CUR,
                                                   DepthToSpaceInferShape);
static RegistryInferShape g_SqueezeInferShape(mindspore::schema::PrimitiveType_Squeeze, SCHEMA_CUR, SqueezeInferShape);
static RegistryInferShape g_RfftInferShape(mindspore::schema::PrimitiveType_Rfft, SCHEMA_CUR, RfftInferShape);
static RegistryInferShape g_CastInferShape(mindspore::schema::PrimitiveType_Cast, SCHEMA_CUR, CastInferShape);
static RegistryInferShape g_SparseToDenseInferShape(mindspore::schema::PrimitiveType_SparseToDense, SCHEMA_CUR,
                                                    SparseToDenseInferShape);
static RegistryInferShape g_Conv2dGradInputInferShape(mindspore::schema::PrimitiveType_Conv2DBackpropInputFusion,
                                                      SCHEMA_CUR, Conv2dGradInputInferShape);
static RegistryInferShape g_QuantDtypeCastInferShape(mindspore::schema::PrimitiveType_QuantDTypeCast, SCHEMA_CUR,
                                                     QuantDtypeCastInferShape);
static RegistryInferShape g_MfccInferShape(mindspore::schema::PrimitiveType_Mfcc, SCHEMA_CUR, MfccInferShape);
static RegistryInferShape g_AssignAddInferShape(mindspore::schema::PrimitiveType_AssignAdd, SCHEMA_CUR,
                                                AssignAddInferShape);
static RegistryInferShape g_LayerNormInferShape(mindspore::schema::PrimitiveType_LayerNorm, SCHEMA_CUR,
                                                LayerNormInferShape);
static RegistryInferShape g_UnsortedSegmentSumInferShape(mindspore::schema::PrimitiveType_UnsortedSegmentSum,
                                                         SCHEMA_CUR, UnsortedSegmentSumInferShape);
static RegistryInferShape g_AddnInferShape(mindspore::schema::PrimitiveType_AddN, SCHEMA_CUR, AddnInferShape);
static RegistryInferShape g_BiasGradInferShape(mindspore::schema::PrimitiveType_BiasGrad, SCHEMA_CUR,
                                               BiasGradInferShape);
static RegistryInferShape g_FullConnectionInferShape(mindspore::schema::PrimitiveType_FullConnection, SCHEMA_CUR,
                                                     FullConnectionInferShape);
static RegistryInferShape g_CropInferShape(mindspore::schema::PrimitiveType_Crop, SCHEMA_CUR, CropInferShape);
static RegistryInferShape g_DropoutGradInferShape(mindspore::schema::PrimitiveType_DropoutGrad, SCHEMA_CUR,
                                                  DropoutGradInferShape);
static RegistryInferShape g_AdamInferShape(mindspore::schema::PrimitiveType_Adam, SCHEMA_CUR, AdamInferShape);
static RegistryInferShape g_FusedBatchnormInferShape(mindspore::schema::PrimitiveType_FusedBatchNorm, SCHEMA_CUR,
                                                     FusedBatchNormInferShape);
static RegistryInferShape g_SoftmaxInferShape(mindspore::schema::PrimitiveType_Softmax, SCHEMA_CUR, SoftMaxInferShape);
static RegistryInferShape g_RoiPoolingInferShape(mindspore::schema::PrimitiveType_ROIPooling, SCHEMA_CUR,
                                                 ROIPoolingInferShape);
static RegistryInferShape g_PoolingGradInferShape(mindspore::schema::PrimitiveType_PoolingGrad, SCHEMA_CUR,
                                                  PoolingGradInferShape);
static RegistryInferShape g_WhileInferShape(mindspore::schema::PrimitiveType_While, SCHEMA_CUR, WhileInferShape);
static RegistryInferShape g_BinaryCrossEntropyInferShape(mindspore::schema::PrimitiveType_BinaryCrossEntropy,
                                                         SCHEMA_CUR, BinaryCrossEntropyInferShape);
static RegistryInferShape g_TileInferShape(mindspore::schema::PrimitiveType_TileFusion, SCHEMA_CUR, TileInferShape);
static RegistryInferShape g_EmbeddingLookupInferShape(mindspore::schema::PrimitiveType_EmbeddingLookupFusion,
                                                      SCHEMA_CUR, EmbeddingLookupInferShape);
static RegistryInferShape g_UnsqueezeInferShape(mindspore::schema::PrimitiveType_Unsqueeze, SCHEMA_CUR,
                                                UnsqueezeInferShape);
// static RegistryInferShape g_MeanInferShape(mindspore::schema::PrimitiveType_Mean, SCHEMA_CUR, MeanInferShape);
static RegistryInferShape g_Nchw2nhwcInferShape(mindspore::schema::PrimitiveType_Nchw2Nhwc, SCHEMA_CUR,
                                                Nchw2NhwcInferShape);
static RegistryInferShape g_TransposeInferShape(mindspore::schema::PrimitiveType_Transpose, SCHEMA_CUR,
                                                TransposeInferShape);
static RegistryInferShape g_GatherNdInferShape(mindspore::schema::PrimitiveType_GatherNd, SCHEMA_CUR,
                                               GatherNdInferShape);
static RegistryInferShape g_BroadcastToInferShape(mindspore::schema::PrimitiveType_BroadcastTo, SCHEMA_CUR,
                                                  BroadcastToInferShape);
static RegistryInferShape g_MaximumGradInferShape(mindspore::schema::PrimitiveType_MaximumGrad, SCHEMA_CUR,
                                                  MaximumGradInferShape);
static RegistryInferShape g_Nhwc2nchwInferShape(mindspore::schema::PrimitiveType_Nhwc2Nchw, SCHEMA_CUR,
                                                Nhwc2NchwInferShape);
static RegistryInferShape g_PowerInferShape(mindspore::schema::PrimitiveType_Power, SCHEMA_CUR, PowerInferShape);
static RegistryInferShape g_RangeInferShape(mindspore::schema::PrimitiveType_Range, SCHEMA_CUR, RangeInferShape);
static RegistryInferShape g_SgdInferShape(mindspore::schema::PrimitiveType_SGD, SCHEMA_CUR, SgdInferShape);
static RegistryInferShape g_ArgminInferShape(mindspore::schema::PrimitiveType_ArgMinFusion, SCHEMA_CUR,
                                             ArgminInferShape);
static RegistryInferShape g_UnstackInferShape(mindspore::schema::PrimitiveType_Unpack, SCHEMA_CUR, UnstackInferShape);
static RegistryInferShape g_AudioSpectrogramInferShape(mindspore::schema::PrimitiveType_AudioSpectrogram, SCHEMA_CUR,
                                                       AudioSpectrogramInferShape);

// static RegistryInferShape g_CommonInferShape(mindspore::schema::PrimitiveType_Common, SCHEMA_CUR, CommonInferShape);
// note: no arithmetic_self
static RegistryInferShape g_BinaryCrossEntropyGradInferShape(mindspore::schema::PrimitiveType_BinaryCrossEntropyGrad,
                                                             SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_ReturnInferShape(mindspore::schema::PrimitiveType_Return, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_ReverseSequenceInferShape(mindspore::schema::PrimitiveType_ReverseSequence, SCHEMA_CUR,
                                                      CommonInferShape);
static RegistryInferShape g_ZerosLikeInferShape(mindspore::schema::PrimitiveType_ZerosLike, SCHEMA_CUR,
                                                CommonInferShape);

// src/ops op with no infershape, follow primitiveC

static RegistryInferShape g_AbsInferShape(mindspore::schema::PrimitiveType_Abs, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_ActivationGradInferShape(mindspore::schema::PrimitiveType_ActivationGrad, SCHEMA_CUR,
                                                     CommonInferShape);
static RegistryInferShape g_ActivationInferShape(mindspore::schema::PrimitiveType_Activation, SCHEMA_CUR,
                                                 CommonInferShape);
static RegistryInferShape g_BatchNormInferShape(mindspore::schema::PrimitiveType_BatchNorm, SCHEMA_CUR,
                                                CommonInferShape);
static RegistryInferShape g_BiasAddInferShape(mindspore::schema::PrimitiveType_BiasAdd, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_CeilInferShape(mindspore::schema::PrimitiveType_Ceil, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_ClipInferShape(mindspore::schema::PrimitiveType_Clip, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_CosInferShape(mindspore::schema::PrimitiveType_Cos, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_DependInferShape(mindspore::schema::PrimitiveType_Depend, SCHEMA_CUR, CommonInferShape);
// note : no Primitive_Dequant
static RegistryInferShape g_DequantInferShape(mindspore::schema::PrimitiveType_OnnxInt8Dequantize, SCHEMA_CUR,
                                              CommonInferShape);
static RegistryInferShape g_EluInferShape(mindspore::schema::PrimitiveType_Elu, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_ExpInferShape(mindspore::schema::PrimitiveType_ExpFusion, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_FakeQuantWithMinMaxVarsInferShape(mindspore::schema::PrimitiveType_FakeQuantWithMinMaxVars,
                                                              SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_FloorInferShape(mindspore::schema::PrimitiveType_Floor, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_IdentityInferShape(mindspore::schema::PrimitiveType_Identity, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_InstanceNormInferShape(mindspore::schema::PrimitiveType_InstanceNorm, SCHEMA_CUR,
                                                   CommonInferShape);
static RegistryInferShape g_L2NormInferShape(mindspore::schema::PrimitiveType_L2NormalizeFusion, SCHEMA_CUR,
                                             CommonInferShape);
static RegistryInferShape g_LeakyReluInferShape(mindspore::schema::PrimitiveType_LeakyRelu, SCHEMA_CUR,
                                                CommonInferShape);

static RegistryInferShape g_LocalResponseNormalizationInferShape(mindspore::schema::PrimitiveType_Lrn, SCHEMA_CUR,
                                                                 CommonInferShape);

static RegistryInferShape g_LogGradInferShape(mindspore::schema::PrimitiveType_LogGrad, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_LogicalNotInferShape(mindspore::schema::PrimitiveType_LogicalNot, SCHEMA_CUR,
                                                 CommonInferShape);
static RegistryInferShape g_LrnInferShape(mindspore::schema::PrimitiveType_Lrn, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_MakeTupleInferShape(mindspore::schema::PrimitiveType_MakeTuple, SCHEMA_CUR,
                                                CommonInferShape);
static RegistryInferShape g_NegInferShape(mindspore::schema::PrimitiveType_Neg, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_NegGradInferShape(mindspore::schema::PrimitiveType_NegGrad, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_PowerGradInferShape(mindspore::schema::PrimitiveType_PowerGrad, SCHEMA_CUR,
                                                CommonInferShape);
static RegistryInferShape g_PReLUGradInferShape(mindspore::schema::PrimitiveType_PReLUFusion, SCHEMA_CUR,
                                                CommonInferShape);
static RegistryInferShape g_QuantInferShape(mindspore::schema::PrimitiveType_OnnxInt8Quantize, SCHEMA_CUR,
                                            CommonInferShape);
static RegistryInferShape g_ReverseInferShape(mindspore::schema::PrimitiveType_ReverseV2, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_RoundInferShape(mindspore::schema::PrimitiveType_Round, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_RsqrtInferShape(mindspore::schema::PrimitiveType_Rsqrt, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_ScaleInferShape(mindspore::schema::PrimitiveType_ScaleFusion, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_SqrtInferShape(mindspore::schema::PrimitiveType_Sqrt, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_SquareInferShape(mindspore::schema::PrimitiveType_Square, SCHEMA_CUR, CommonInferShape);
static RegistryInferShape g_TupleGetItemInferShape(mindspore::schema::PrimitiveType_TupleGetItem, SCHEMA_CUR,
                                                   CommonInferShape);

static RegistryInferShape g_LshProjectionInferShape(mindspore::schema::PrimitiveType_LshProjection, SCHEMA_CUR,
                                                    LshProjectionInferShape);
static RegistryInferShape g_SoftmaxCrossEntropyInferShape(mindspore::schema::PrimitiveType_SoftmaxCrossEntropy,
                                                          SCHEMA_CUR, SoftmaxCrossEntropyInferShape);

// static RegistryInferShape g_ArithmeticCompareInferShape(mindspore::schema::PrimitiveType_ArithmeticCompare,
// SCHEMA_CUR, ArithmeticCompareInferShape);
static RegistryInferShape g_LessInferShape(mindspore::schema::PrimitiveType_Less, SCHEMA_CUR,
                                           ArithmeticCompareInferShape);
static RegistryInferShape g_EqualInferShape(mindspore::schema::PrimitiveType_Equal, SCHEMA_CUR,
                                            ArithmeticCompareInferShape);
static RegistryInferShape g_LessEqualInferShape(mindspore::schema::PrimitiveType_LessEqual, SCHEMA_CUR,
                                                ArithmeticCompareInferShape);
static RegistryInferShape g_GreaterInferShape(mindspore::schema::PrimitiveType_Greater, SCHEMA_CUR,
                                              ArithmeticCompareInferShape);
static RegistryInferShape g_GreaterEqualInferShape(mindspore::schema::PrimitiveType_GreaterEqual, SCHEMA_CUR,
                                                   ArithmeticCompareInferShape);
static RegistryInferShape g_NotEqualInferShape(mindspore::schema::PrimitiveType_NotEqual, SCHEMA_CUR,
                                               ArithmeticCompareInferShape);

static RegistryInferShape g_GroupConv2dGradInputInferShape(mindspore::schema::PrimitiveType_GroupConv2DGradInput,
                                                           SCHEMA_CUR, GroupConv2dGradInputInferShape);
static RegistryInferShape g_ShapeInferShape(mindspore::schema::PrimitiveType_Shape, SCHEMA_CUR, ShapeInferShape);
static RegistryInferShape g_ReshapeInferShape(mindspore::schema::PrimitiveType_Reshape, SCHEMA_CUR, ReshapeInferShape);
static RegistryInferShape g_OneHotInferShape(mindspore::schema::PrimitiveType_OneHot, SCHEMA_CUR, OneHotInferShape);
static RegistryInferShape g_FftImagInferShape(mindspore::schema::PrimitiveType_FftImag, SCHEMA_CUR, FftImagInferShape);
static RegistryInferShape g_LstmInferShape(mindspore::schema::PrimitiveType_LSTM, SCHEMA_CUR, LstmInferShape);
static RegistryInferShape g_ReduceInferShape(mindspore::schema::PrimitiveType_ReduceFusion, SCHEMA_CUR,
                                             ReduceInferShape);
static RegistryInferShape g_FlattenInferShape(mindspore::schema::PrimitiveType_Flatten, SCHEMA_CUR, FlattenInferShape);
static RegistryInferShape g_CustomNormalizeInferShape(mindspore::schema::PrimitiveType_CustomNormalize, SCHEMA_CUR,
                                                      CustomNormalizeInferShape);
static RegistryInferShape g_NonMaxSuppressionInferShape(mindspore::schema::PrimitiveType_NonMaxSuppression, SCHEMA_CUR,
                                                        NonMaxSuppressionInferShape);
static RegistryInferShape g_CustomExtractFeaturesInferShape(mindspore::schema::PrimitiveType_CustomExtractFeatures,
                                                            SCHEMA_CUR, CustomExtractFeaturesInferShape);
static RegistryInferShape g_ArgmaxInferShape(mindspore::schema::PrimitiveType_ArgMaxFusion, SCHEMA_CUR,
                                             ArgmaxInferShape);
static RegistryInferShape g_UniqueInferShape(mindspore::schema::PrimitiveType_Unique, SCHEMA_CUR, UniqueInferShape);

static RegistryInferShape g_TensorListFromTensorInferShape(mindspore::schema::PrimitiveType_TensorListFromTensor,
                                                           SCHEMA_CUR, TensorListFromTensorInferShape);
static RegistryInferShape g_TensorListGetItemInferShape(mindspore::schema::PrimitiveType_TensorListGetItem, SCHEMA_CUR,
                                                        TensorListGetItemInferShape);
static RegistryInferShape g_TensorListReserveInferShape(mindspore::schema::PrimitiveType_TensorListReserve, SCHEMA_CUR,
                                                        TensorListReserveInferShape);
static RegistryInferShape g_TensorListSetItemInferShape(mindspore::schema::PrimitiveType_TensorListSetItem, SCHEMA_CUR,
                                                        TensorListSetItemInferShape);
static RegistryInferShape g_TensorListStackInferShape(mindspore::schema::PrimitiveType_TensorListStack, SCHEMA_CUR,
                                                      TensorListStackInferShape);
static RegistryInferShape g_PartialInferShape(mindspore::schema::PrimitiveType_Partial, SCHEMA_CUR, PartialInferShape);
static RegistryInferShape g_MergeInferShape(mindspore::schema::PrimitiveType_Merge, SCHEMA_CUR, MergeInferShape);
static RegistryInferShape g_SwitchInferShape(mindspore::schema::PrimitiveType_Switch, SCHEMA_CUR, SwitchInferShape);
static RegistryInferShape g_AssertOpInferShape(mindspore::schema::PrimitiveType_Assert, SCHEMA_CUR, AssertOpInferShape);
static RegistryInferShape g_SparseSoftmaxCrossEntropyInferShape(
  mindspore::schema::PrimitiveType_SparseSoftmaxCrossEntropy, SCHEMA_CUR, SparseSoftmaxCrossEntropyInferShape);
static RegistryInferShape g_DropoutInferShape(mindspore::schema::PrimitiveType_Dropout, SCHEMA_CUR, DropoutInferShape);
static RegistryInferShape g_PriorBoxInferShape(mindspore::schema::PrimitiveType_PriorBox, SCHEMA_CUR,
                                               PriorBoxInferShape);
static RegistryInferShape g_MinimumGradInferShape(mindspore::schema::PrimitiveType_MinimumGrad, SCHEMA_CUR,
                                                  MaximumGradInferShape);
}  // namespace lite
}  // namespace mindspore
