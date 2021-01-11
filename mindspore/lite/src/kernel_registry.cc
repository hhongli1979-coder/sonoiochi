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
#include "src/kernel_registry.h"
#include "include/errorcode.h"
#include "src/ops/populate/populate_register.h"
#include "src/common/version_manager.h"
#include "src/common/prim_util.h"
#include "nnacl/pooling_parameter.h"
#ifdef ENABLE_ARM64
#include <asm/hwcap.h>
#include "common/utils.h"
#include "src/common/log_adapter.h"
#include "src/common/utils.h"
#endif

using mindspore::kernel::kCPU;
using mindspore::kernel::KERNEL_ARCH;
using mindspore::kernel::KernelCreator;
using mindspore::kernel::KernelKey;

namespace mindspore::lite {
namespace {
static std::unordered_map<int, int> g_type_v0_to_cur_ = {
  {schema::v0::PrimitiveType_Concat, schema::PrimitiveType_Concat},
  {schema::v0::PrimitiveType_SoftMax, schema::PrimitiveType_Softmax},
  {schema::v0::PrimitiveType_Activation, schema::PrimitiveType_Activation},
  {schema::v0::PrimitiveType_Conv2D, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_FusedBatchNorm, schema::PrimitiveType_FusedBatchNorm},
  {schema::v0::PrimitiveType_BatchNorm, schema::PrimitiveType_BatchNorm},
  {schema::v0::PrimitiveType_BiasAdd, schema::PrimitiveType_BiasAdd},
  {schema::v0::PrimitiveType_ROIPooling, schema::PrimitiveType_ROIPooling},
  {schema::v0::PrimitiveType_DepthwiseConv2D, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_DeDepthwiseConv2D, schema::PrimitiveType_Conv2dTransposeFusion},
  {schema::v0::PrimitiveType_Resize, schema::PrimitiveType_Resize},
  {schema::v0::PrimitiveType_DetectionPostProcess, schema::PrimitiveType_DetectionPostProcess},
  {schema::v0::PrimitiveType_DeConv2D, schema::PrimitiveType_Conv2dTransposeFusion},
  {schema::v0::PrimitiveType_Scale, schema::PrimitiveType_ScaleFusion},
  {schema::v0::PrimitiveType_Reshape, schema::PrimitiveType_Reshape},
  {schema::v0::PrimitiveType_Eltwise, schema::PrimitiveType_Eltwise},
  {schema::v0::PrimitiveType_Add, schema::PrimitiveType_AddFusion},
  {schema::v0::PrimitiveType_Sub, schema::PrimitiveType_SubFusion},
  {schema::v0::PrimitiveType_MatMul, schema::PrimitiveType_MatMul},
  {schema::v0::PrimitiveType_StridedSlice, schema::PrimitiveType_StridedSlice},
  {schema::v0::PrimitiveType_Power, schema::PrimitiveType_Power},
  {schema::v0::PrimitiveType_Slice, schema::PrimitiveType_SliceFusion},
  {schema::v0::PrimitiveType_Stack, schema::PrimitiveType_Stack},
  {schema::v0::PrimitiveType_Mul, schema::PrimitiveType_MulFusion},
  {schema::v0::PrimitiveType_RealDiv, schema::PrimitiveType_RealDiv},
  {schema::v0::PrimitiveType_Pad, schema::PrimitiveType_PadFusion},
  {schema::v0::PrimitiveType_Maximum, schema::PrimitiveType_Maximum},
  {schema::v0::PrimitiveType_Minimum, schema::PrimitiveType_Minimum},
  {schema::v0::PrimitiveType_PReLU, schema::PrimitiveType_PReLUFusion},
  {schema::v0::PrimitiveType_LeakyReLU, schema::PrimitiveType_LeakyRelu},
  {schema::v0::PrimitiveType_ArgMax, schema::PrimitiveType_ArgMaxFusion},
  {schema::v0::PrimitiveType_ArgMin, schema::PrimitiveType_ArgMinFusion},
  {schema::v0::PrimitiveType_Exp, schema::PrimitiveType_ExpFusion},
  {schema::v0::PrimitiveType_Crop, schema::PrimitiveType_Crop},
  {schema::v0::PrimitiveType_Range, schema::PrimitiveType_Range},
  {schema::v0::PrimitiveType_Rsqrt, schema::PrimitiveType_Rsqrt},
  {schema::v0::PrimitiveType_ExpandDims, schema::PrimitiveType_ExpandDims},
  {schema::v0::PrimitiveType_Tile, schema::PrimitiveType_TileFusion},
  {schema::v0::PrimitiveType_Cast, schema::PrimitiveType_Cast},
  {schema::v0::PrimitiveType_Shape, schema::PrimitiveType_Shape},
  {schema::v0::PrimitiveType_Nchw2Nhwc, schema::PrimitiveType_Transpose},
  {schema::v0::PrimitiveType_Nhwc2Nchw, schema::PrimitiveType_Transpose},
  {schema::v0::PrimitiveType_QuantDTypeCast, schema::PrimitiveType_QuantDTypeCast},
  {schema::v0::PrimitiveType_Split, schema::PrimitiveType_Split},
  {schema::v0::PrimitiveType_Permute, schema::PrimitiveType_Transpose},
  {schema::v0::PrimitiveType_FakeQuantWithMinMaxVars, schema::PrimitiveType_FakeQuantWithMinMaxVars},
  {schema::v0::PrimitiveType_Equal, schema::PrimitiveType_Equal},
  {schema::v0::PrimitiveType_Less, schema::PrimitiveType_Less},
  {schema::v0::PrimitiveType_Greater, schema::PrimitiveType_Greater},
  {schema::v0::PrimitiveType_NotEqual, schema::PrimitiveType_NotEqual},
  {schema::v0::PrimitiveType_LessEqual, schema::PrimitiveType_LessEqual},
  {schema::v0::PrimitiveType_GreaterEqual, schema::PrimitiveType_GreaterEqual},
  {schema::v0::PrimitiveType_Min, schema::PrimitiveType_Min},
  {schema::v0::PrimitiveType_Floor, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_Abs, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_Neg, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_Cos, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_Sin, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_Sqrt, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_Square, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_Log, schema::PrimitiveType_Conv2DFusion},
  {schema::v0::PrimitiveType_Tan, schema::PrimitiveType_Tan},
  {schema::v0::PrimitiveType_Atan, schema::PrimitiveType_Atan},
  {schema::v0::PrimitiveType_Asin, schema::PrimitiveType_Asin},
  {schema::v0::PrimitiveType_Clip, schema::PrimitiveType_Clip},
  {schema::v0::PrimitiveType_Transpose, schema::PrimitiveType_Transpose},
  {schema::v0::PrimitiveType_Squeeze, schema::PrimitiveType_Squeeze},
  {schema::v0::PrimitiveType_Unsqueeze, schema::PrimitiveType_Unsqueeze},
  {schema::v0::PrimitiveType_Upsample, schema::PrimitiveType_Upsample},
  {schema::v0::PrimitiveType_Dropout, schema::PrimitiveType_Dropout},
  {schema::v0::PrimitiveType_Broadcast, schema::PrimitiveType_Broadcast},
  {schema::v0::PrimitiveType_BroadcastTo, schema::PrimitiveType_BroadcastTo},
  {schema::v0::PrimitiveType_Lrn, schema::PrimitiveType_Lrn},
  {schema::v0::PrimitiveType_ZerosLike, schema::PrimitiveType_ZerosLike},
  {schema::v0::PrimitiveType_TopK, schema::PrimitiveType_TopKFusion},
  {schema::v0::PrimitiveType_SpaceToDepth, schema::PrimitiveType_SpaceToDepth},
  {schema::v0::PrimitiveType_SpaceToBatch, schema::PrimitiveType_SpaceToBatch},
  {schema::v0::PrimitiveType_SparseToDense, schema::PrimitiveType_SparseToDense},
  {schema::v0::PrimitiveType_ReverseSequence, schema::PrimitiveType_ReverseSequence},
  {schema::v0::PrimitiveType_Rank, schema::PrimitiveType_Rank},
  {schema::v0::PrimitiveType_Gather, schema::PrimitiveType_Gather},
  {schema::v0::PrimitiveType_GatherNd, schema::PrimitiveType_GatherNd},
  {schema::v0::PrimitiveType_Fill, schema::PrimitiveType_Fill},
  {schema::v0::PrimitiveType_Elu, schema::PrimitiveType_Elu},
  {schema::v0::PrimitiveType_DepthToSpace, schema::PrimitiveType_DepthToSpace},
  {schema::v0::PrimitiveType_BatchToSpace, schema::PrimitiveType_BatchToSpace},
  {schema::v0::PrimitiveType_AddN, schema::PrimitiveType_AddN},
  {schema::v0::PrimitiveType_Ceil, schema::PrimitiveType_Ceil},
  {schema::v0::PrimitiveType_EmbeddingLookup, schema::PrimitiveType_EmbeddingLookupFusion},
  {schema::v0::PrimitiveType_EmbeddingLookupSparse, schema::PrimitiveType_EmbeddingLookupSparse},
  {schema::v0::PrimitiveType_FloorDiv, schema::PrimitiveType_FloorDiv},
  {schema::v0::PrimitiveType_FloorMod, schema::PrimitiveType_FloorMod},
  {schema::v0::PrimitiveType_L2Norm, schema::PrimitiveType_L2NormalizeFusion},
  {schema::v0::PrimitiveType_LocalResponseNormalization, schema::PrimitiveType_Lrn},
  {schema::v0::PrimitiveType_MatrixDiag, schema::PrimitiveType_MatrixDiag},
  {schema::v0::PrimitiveType_Reduce, schema::PrimitiveType_ReduceFusion},
  {schema::v0::PrimitiveType_Reverse, schema::PrimitiveType_ReverseV2},
  {schema::v0::PrimitiveType_Round, schema::PrimitiveType_Round},
  {schema::v0::PrimitiveType_Select, schema::PrimitiveType_Select},
  {schema::v0::PrimitiveType_Scatter, schema::PrimitiveType_Scatter},
  {schema::v0::PrimitiveType_ScatterND, schema::PrimitiveType_ScatterNd},
  {schema::v0::PrimitiveType_ConstantOfShape, schema::PrimitiveType_ConstantOfShape},
  {schema::v0::PrimitiveType_Unique, schema::PrimitiveType_Unique},
  {schema::v0::PrimitiveType_Unstack, schema::PrimitiveType_Unpack},
  {schema::v0::PrimitiveType_LogicalAnd, schema::PrimitiveType_LogicalAnd},
  {schema::v0::PrimitiveType_LogicalOr, schema::PrimitiveType_LogicalOr},
  {schema::v0::PrimitiveType_LogicalXor, schema::PrimitiveType_LogicalXor},
  {schema::v0::PrimitiveType_LogicalNot, schema::PrimitiveType_LogicalNot},
  {schema::v0::PrimitiveType_FakeQuantWithMinMax, schema::PrimitiveType_FakeQuantWithMinMax},
  {schema::v0::PrimitiveType_FakeQuantWithMinMaxPerChannel, schema::PrimitiveType_FakeQuantWithMinMaxPerChannel},
  {schema::v0::PrimitiveType_SquaredDifference, schema::PrimitiveType_SquaredDifference},
  {schema::v0::PrimitiveType_Flatten, schema::PrimitiveType_Flatten},
  {schema::v0::PrimitiveType_FlattenGrad, schema::PrimitiveType_FlattenGrad},
  {schema::v0::PrimitiveType_Div, schema::PrimitiveType_DivFusion},
  {schema::v0::PrimitiveType_Where, schema::PrimitiveType_Where},
  {schema::v0::PrimitiveType_OneHot, schema::PrimitiveType_OneHot},
  {schema::v0::PrimitiveType_Lstm, schema::PrimitiveType_LSTM},
  {schema::v0::PrimitiveType_Conv2DGradFilter, schema::PrimitiveType_Conv2DBackpropFilterFusion},
  {schema::v0::PrimitiveType_Conv2DGradInput, schema::PrimitiveType_Conv2DBackpropInputFusion},
  {schema::v0::PrimitiveType_GroupConv2DGradInput, schema::PrimitiveType_Conv2DBackpropInputFusion},
  {schema::v0::PrimitiveType_PoolingGrad, schema::PrimitiveType_PoolingGrad},
  {schema::v0::PrimitiveType_BNGrad, schema::PrimitiveType_BNGrad},
  {schema::v0::PrimitiveType_Assign, schema::PrimitiveType_Assign},
  {schema::v0::PrimitiveType_ApplyMomentum, schema::PrimitiveType_ApplyMomentum},
  {schema::v0::PrimitiveType_BiasGrad, schema::PrimitiveType_BiasGrad},
  {schema::v0::PrimitiveType_SoftmaxCrossEntropy, schema::PrimitiveType_SoftmaxCrossEntropy},
  {schema::v0::PrimitiveType_AddGrad, schema::PrimitiveType_AddGrad},
  {schema::v0::PrimitiveType_SubGrad, schema::PrimitiveType_SubGrad},
  {schema::v0::PrimitiveType_MulGrad, schema::PrimitiveType_MulGrad},
  {schema::v0::PrimitiveType_DivGrad, schema::PrimitiveType_DivGrad},
  {schema::v0::PrimitiveType_PowerGrad, schema::PrimitiveType_PowerGrad},
  {schema::v0::PrimitiveType_ActivationGrad, schema::PrimitiveType_ActivationGrad},
  {schema::v0::PrimitiveType_PriorBox, schema::PrimitiveType_PriorBox},
  {schema::v0::PrimitiveType_SpaceToBatchND, schema::PrimitiveType_SpaceToBatchND},
  {schema::v0::PrimitiveType_Depend, schema::PrimitiveType_Depend},
  {schema::v0::PrimitiveType_Custom, schema::PrimitiveType_Custom},
  {schema::v0::PrimitiveType_BlackBox, schema::PrimitiveType_BlackBox},
  {schema::v0::PrimitiveType_NegGrad, schema::PrimitiveType_NegGrad},
  {schema::v0::PrimitiveType_LogGrad, schema::PrimitiveType_LogGrad},
  {schema::v0::PrimitiveType_BatchToSpaceND, schema::PrimitiveType_BatchToSpaceND},
  {schema::v0::PrimitiveType_LshProjection, schema::PrimitiveType_LshProjection},
  {schema::v0::PrimitiveType_HashtableLookup, schema::PrimitiveType_HashtableLookup},
  {schema::v0::PrimitiveType_SkipGram, schema::PrimitiveType_SkipGram},
  {schema::v0::PrimitiveType_DeConv2DGradFilter, schema::PrimitiveType_DeConv2DGradFilter},
  {schema::v0::PrimitiveType_CustomPredict, schema::PrimitiveType_CustomPredict},
  {schema::v0::PrimitiveType_CustomNormalize, schema::PrimitiveType_CustomNormalize},
  {schema::v0::PrimitiveType_CustomExtractFeatures, schema::PrimitiveType_CustomExtractFeatures},
  {schema::v0::PrimitiveType_AudioSpectrogram, schema::PrimitiveType_AudioSpectrogram},
  {schema::v0::PrimitiveType_Mfcc, schema::PrimitiveType_Mfcc},
  {schema::v0::PrimitiveType_Rfft, schema::PrimitiveType_Rfft},
  {schema::v0::PrimitiveType_FftReal, schema::PrimitiveType_FftReal},
  {schema::v0::PrimitiveType_FftImag, schema::PrimitiveType_FftImag},
  {schema::v0::PrimitiveType_Sgd, schema::PrimitiveType_SGD},
  {schema::v0::PrimitiveType_Adam, schema::PrimitiveType_Adam},
  {schema::v0::PrimitiveType_Loop, schema::PrimitiveType_Loop},
  {schema::v0::PrimitiveType_NonMaxSuppression, schema::PrimitiveType_NonMaxSuppression},
  {schema::v0::PrimitiveType_InstanceNorm, schema::PrimitiveType_InstanceNorm},
  {schema::v0::PrimitiveType_Identity, schema::PrimitiveType_Identity},
  {schema::v0::PrimitiveType_LayerNorm, schema::PrimitiveType_LayerNormFusion},
  {schema::v0::PrimitiveType_While, schema::PrimitiveType_While},
  {schema::v0::PrimitiveType_ControlDepend, schema::PrimitiveType_ControlDepend},
  {schema::v0::PrimitiveType_UnsortedSegmentSum, schema::PrimitiveType_UnsortedSegmentSum},
  {schema::v0::PrimitiveType_AssignAdd, schema::PrimitiveType_AssignAdd},
  {schema::v0::PrimitiveType_OnesLike, schema::PrimitiveType_OnesLike},
  {schema::v0::PrimitiveType_BinaryCrossEntropyGrad, schema::PrimitiveType_BinaryCrossEntropyGrad},
  {schema::v0::PrimitiveType_BinaryCrossEntropy, schema::PrimitiveType_BinaryCrossEntropy},
  {schema::v0::PrimitiveType_LpNormalization, schema::PrimitiveType_LpNormalization},
  {schema::v0::PrimitiveType_DropoutGrad, schema::PrimitiveType_DropoutGrad},
  {schema::v0::PrimitiveType_MaximumGrad, schema::PrimitiveType_MaximumGrad},
  {schema::v0::PrimitiveType_MinimumGrad, schema::PrimitiveType_MinimumGrad},
  {schema::v0::PrimitiveType_Switch, schema::PrimitiveType_Switch},
  {schema::v0::PrimitiveType_Partial, schema::PrimitiveType_PartialFusion},
  {schema::v0::PrimitiveType_TensorListFromTensor, schema::PrimitiveType_TensorListFromTensor},
  {schema::v0::PrimitiveType_TensorListStack, schema::PrimitiveType_TensorListStack},
  {schema::v0::PrimitiveType_TensorListGetItem, schema::PrimitiveType_TensorListGetItem},
  {schema::v0::PrimitiveType_TensorListSetItem, schema::PrimitiveType_TensorListSetItem},
  {schema::v0::PrimitiveType_TensorListReserve, schema::PrimitiveType_TensorListReserve},
  {schema::v0::PrimitiveType_All, schema::PrimitiveType_All},
  {schema::v0::PrimitiveType_Assert, schema::PrimitiveType_Assert},
  {schema::v0::PrimitiveType_Adder, schema::PrimitiveType_AdderFusion},
  {schema::v0::PrimitiveType_SparseSoftmaxCrossEntropy, schema::PrimitiveType_SparseSoftmaxCrossEntropy},
  {schema::v0::PrimitiveType_SmoothL1Loss, schema::PrimitiveType_SmoothL1Loss},
  {schema::v0::PrimitiveType_SmoothL1LossGrad, schema::PrimitiveType_SmoothL1LossGrad},
  {schema::v0::PrimitiveType_SigmoidCrossEntropyWithLogits, schema::PrimitiveType_SigmoidCrossEntropyWithLogits},
  {schema::v0::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad,
   schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad},
  {schema::v0::PrimitiveType_Reciprocal, schema::PrimitiveType_Reciprocal},
  {schema::v0::PrimitiveType_Merge, schema::PrimitiveType_Merge},
  {schema::v0::PrimitiveType_Mod, schema::PrimitiveType_Mod},
};
}  // namespace
KernelRegistry *KernelRegistry::GetInstance() {
  static KernelRegistry instance;

  std::unique_lock<std::mutex> malloc_creator_array(instance.lock_);
  if (instance.creator_arrays_ == nullptr) {
    instance.creator_arrays_ = reinterpret_cast<KernelCreator *>(malloc(array_size_ * sizeof(KernelRegistry)));
    if (instance.creator_arrays_ == nullptr) {
      return nullptr;
    }
  }
  return &instance;
}

int KernelRegistry::Init() {
#ifdef ENABLE_ARM64
  if (mindspore::lite::IsSupportSDot()) {
    MS_LOG(INFO) << "The current device supports Sdot.";
  } else {
    MS_LOG(INFO) << "The current device NOT supports Sdot.";
  }
  if (mindspore::lite::IsSupportFloat16()) {
    MS_LOG(INFO) << "The current device supports float16.";
  } else {
    MS_LOG(INFO) << "The current device NOT supports float16.";
  }
#endif
  return RET_OK;
}

kernel::KernelCreator KernelRegistry::GetCreator(const KernelKey &desc, OpParameter *parameter) {
  int index = GetCreatorFuncIndex(desc, parameter);
  if (index >= array_size_) {
    MS_LOG(ERROR) << "invalid kernel key, arch " << desc.arch << ", data_type" << desc.data_type << ",op type "
                  << desc.type;
    return nullptr;
  }
  auto it = creator_arrays_[index];
  if (it != nullptr) {
    return it;
  }
  return nullptr;
}
int KernelRegistry::GetCreatorFuncIndex(const kernel::KernelKey desc, OpParameter *parameter) {
  int index;
  int device_index = static_cast<int>(desc.arch) - kKernelArch_MIN;
  int dType_index = static_cast<int>(desc.data_type) - kNumberTypeBegin;
  int op_index = static_cast<int>(desc.type);
  // if (VersionManager::GetInstance()->GetSchemaVersion() == SCHEMA_V0) {
  //   auto iter = g_type_v0_to_cur_.find(op_index);
  //   if (iter != g_type_v0_to_cur_.end()) {
  //     op_index = iter->second;
  //   } else if (op_index == schema::v0::PrimitiveType_Pooling) {
  //     auto param = reinterpret_cast<PoolingParameter *>(parameter);
  //     switch (param->pool_mode_) {
  //       case PoolMode_AvgPool:
  //         op_index = schema::PrimitiveType_AvgPoolFusion;
  //         break;
  //       case PoolMode_MaxPool:
  //         op_index = schema::PrimitiveType_MaxPoolFusion;
  //         break;
  //       case PoolMode_No:
  //       default:
  //         MS_LOG(ERROR) << "invalid pool mode:" << param->pool_mode_;
  //         break;
  //     }
  //   } else {
  //     MS_LOG(ERROR) << "Can not find v0 primitive type: " << op_index;
  //     return -1;
  //   }
  // }
  index = device_index * data_type_length_ * op_type_length_ + dType_index * op_type_length_ + op_index;
  return index;
}

void KernelRegistry::RegKernel(const KernelKey desc, const kernel::KernelCreator creator) {
  int index = GetCreatorFuncIndex(desc);
  if (index >= array_size_) {
    MS_LOG(ERROR) << "invalid kernel key, arch " << desc.arch << ", data_type" << desc.data_type << ",op type "
                  << desc.type;
    return;
  }
  creator_arrays_[index] = creator;
}

void KernelRegistry::RegKernel(KERNEL_ARCH arch, TypeId data_type, int op_type, kernel::KernelCreator creator) {
  KernelKey desc = {arch, data_type, op_type};
  int index = GetCreatorFuncIndex(desc);
  if (index >= array_size_) {
    MS_LOG(ERROR) << "invalid kernel key, arch " << desc.arch << ", data_type" << desc.data_type << ",op type "
                  << desc.type;
    return;
  }
  creator_arrays_[index] = creator;
}

bool KernelRegistry::Merge(const std::unordered_map<KernelKey, KernelCreator> &new_creators) { return false; }

KernelRegistry::~KernelRegistry() {
  KernelRegistry *instance = GetInstance();
  std::unique_lock<std::mutex> malloc_creator_array(instance->lock_);
  if (instance->creator_arrays_ != nullptr) {
    free(instance->creator_arrays_);
    instance->creator_arrays_ = nullptr;
  }
}

kernel::LiteKernel *KernelRegistry::GetKernel(const std::vector<Tensor *> &in_tensors,
                                              const std::vector<Tensor *> &out_tensors, const void *primitive,
                                              const InnerContext *ctx, const kernel::KernelKey &key,
                                              OpParameter *parameter) {
  MS_ASSERT(primitive != nullptr);
  MS_ASSERT(ctx != nullptr);
  auto creator = GetCreator(key, parameter);
  if (creator != nullptr) {
    auto kernel = creator(in_tensors, out_tensors, parameter, ctx, key);
    if (kernel != nullptr) {
      kernel->set_desc(key);
    }
    return kernel;
  }
  return nullptr;
}
}  // namespace mindspore::lite
