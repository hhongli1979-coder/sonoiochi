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
 * limitations under the cense.
 */

#include "src/common/ops/cache/op_parameter_cache.h"
#include <numeric>
#include <vector>
#include "src/common/log_util.h"
#include "op_parameters_header.h"
#include "src/common/ops/cache/op_parameter_cache_register.h"

namespace mindspore {
namespace lite {
namespace cache {
namespace {
std::map<int, size_t> kOneLevelOpParameter;
std::map<int, ComputeFunc> kComputeFunc;
std::map<int, CacheFunc> kCacheFuncs;
}  // namespace

void Register(int type, size_t size) { kOneLevelOpParameter[type] = size; }
void Register(int type, ComputeFunc compute_func, CacheFunc cache_func) {
  kComputeFunc[type] = compute_func;
  kCacheFuncs[type] = cache_func;
}

OpParameterCacheRegister::OpParameterCacheRegister(int type, size_t size) noexcept { Register(type, size); }
OpParameterCacheRegister::OpParameterCacheRegister(int type, ComputeFunc compute_func, CacheFunc cache_func) noexcept {
  Register(type, compute_func, cache_func);
}

int OpParameterCache::Cache(const std::vector<OpParameter *> &op_parameters, mindspore::cache::CacheT *container) {
  MS_CHECK_TRUE_MSG(container != nullptr, RET_NULL_PTR, "Cache container is a nullptr.");
  MS_CHECK_TRUE_MSG(container->kernels.size() == op_parameters.size(), RET_ERROR,
                    "Kernel must be cached before op_parameter.");
  std::vector<size_t> op_parameters_size = CountEachOpParameter(op_parameters);
  MS_CHECK_TRUE_MSG(op_parameters.size() == op_parameters_size.size(), RET_ERROR,
                    "Count size of each op_parameter failed.");
  DoCache(op_parameters, container, op_parameters_size);
  return RET_OK;
}

std::vector<size_t> OpParameterCache::CountEachOpParameter(const std::vector<OpParameter *> &op_parameters) {
  std::vector<size_t> op_parameters_size(op_parameters.size(), 0);
  for (size_t i = 0; i < op_parameters.size(); ++i) {
    auto op_parameter = op_parameters[i];
    MS_CHECK_TRUE_MSG(op_parameter != nullptr, {}, "Exist op_parameter is a nullptr.");
    auto iter = kOneLevelOpParameter.find(op_parameter->type_);
    if (iter != kOneLevelOpParameter.end()) {
      op_parameters_size[i] = iter->second;
      continue;
    }
    auto iter1 = kComputeFunc.find(op_parameter->type_);
    if (iter1 == kComputeFunc.end()) {
      MS_LOG(ERROR) << "Exist op_parameter, its size cannot be determined.";
      return {};
    }
    auto size = iter1->second(op_parameter);
    op_parameters_size[i] = size;
  }
  return op_parameters_size;
}

void OpParameterCache::DoCache(const std::vector<OpParameter *> &op_parameters, mindspore::cache::CacheT *container,
                               const std::vector<size_t> &sizes) {
  auto offset = container->data.size();
  auto total_size = std::accumulate(sizes.begin(), sizes.end(), static_cast<size_t>(0)) + offset;
  container->data.resize(total_size);
  auto buffer = container->data.data();
  for (size_t i = 0; i < sizes.size(); ++i) {
    container->kernels[i]->attrOffset = static_cast<int32_t>(offset);
    auto op_parameter = op_parameters[i];
    auto iter = kOneLevelOpParameter.find(op_parameter->type_);
    if (iter != kOneLevelOpParameter.end()) {
      (void)memcpy(buffer + offset, op_parameter, sizes[i]);
      offset += sizes[i];
      continue;
    }
    auto iter1 = kCacheFuncs.find(op_parameter->type_);
    MS_ASSERT(iter1 != kCacheFuncs.end());
    if (iter1 == kCacheFuncs.end()) {
      return;
    }
    iter1->second(op_parameter, buffer + offset);
    offset += sizes[i];
  }
}

size_t SplitComputer(const OpParameter *param) {
  MS_ASSERT(param != nullptr);
  auto split_param = reinterpret_cast<const SplitParameter *>(param);
  return sizeof(SplitParameter) + static_cast<size_t>(split_param->num_split_) * sizeof(int);
}

void SplitCache(const OpParameter *param, void *buffer) {
  MS_ASSERT(param != nullptr);
  auto split_struct_size = sizeof(SplitParameter);
  (void)memcpy(buffer, param, split_struct_size);
  auto split_param = reinterpret_cast<const SplitParameter *>(param);
  auto mem_of_split_sizes = static_cast<size_t>(split_param->num_split_) * sizeof(int);
  (void)memcpy(static_cast<uint8_t *>(buffer) + split_struct_size, split_param->split_sizes_, mem_of_split_sizes);
}

REG_CACHE0(PrimType_Activation, sizeof(ActivationParameter))
REG_CACHE0(PrimType_Adam, sizeof(OpParameter))
REG_CACHE0(PrimType_AddFusion, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_AdderFusion, sizeof(ConvParameter))
REG_CACHE0(PrimType_AllGather, sizeof(AllGatherParameter))
REG_CACHE0(PrimType_ArgMaxFusion, sizeof(ArgMinMaxParameter))
REG_CACHE0(PrimType_ArgMinFusion, sizeof(ArgMinMaxParameter))
REG_CACHE0(PrimType_MinimumGrad, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_MaximumGrad, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_RealDiv, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_LogicalAnd, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_LogicalOr, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_Equal, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_NotEqual, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_Less, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_LessEqual, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_Greater, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_GreaterEqual, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_Maximum, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_Minimum, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_FloorDiv, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_FloorMod, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_Mod, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_SquaredDifference, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_BiasAddGrad, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_AbsGrad, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_Abs, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Cos, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Sin, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Log, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Neg, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_NegGrad, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_LogGrad, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Sqrt, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Square, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Rsqrt, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_LogicalNot, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Floor, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Ceil, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Round, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Reciprocal, sizeof(ArithmeticSelfParameter))
REG_CACHE0(PrimType_Assert, sizeof(OpParameter))
REG_CACHE0(PrimType_AssignAdd, sizeof(OpParameter))
REG_CACHE0(PrimType_Assign, sizeof(OpParameter))
REG_CACHE0(PrimType_Attention, sizeof(AttentionParameter))
REG_CACHE0(PrimType_BatchNorm, sizeof(BatchNormParameter))
REG_CACHE0(PrimType_BatchToSpace, sizeof(BatchToSpaceParameter))
REG_CACHE0(PrimType_BatchToSpaceND, sizeof(BatchToSpaceParameter))
REG_CACHE0(PrimType_BiasAdd, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_BroadcastTo, sizeof(BroadcastToParameter))
REG_CACHE0(PrimType_Call, sizeof(CallParameter))
REG_CACHE0(PrimType_Cast, sizeof(OpParameter))
REG_CACHE0(PrimType_Clip, sizeof(ClipParameter))
REG_CACHE0(PrimType_AddN, sizeof(OpParameter))
REG_CACHE0(PrimType_ZerosLike, sizeof(OpParameter))
REG_CACHE0(PrimType_Depend, sizeof(OpParameter))
REG_CACHE0(PrimType_Switch, sizeof(OpParameter))
REG_CACHE0(PrimType_Log1p, sizeof(OpParameter))
REG_CACHE0(PrimType_Concat, sizeof(ConcatParameter))
REG_CACHE0(PrimType_ConstantOfShape, sizeof(ConstantOfShapeParameter))
REG_CACHE0(PrimType_Conv2DFusion, sizeof(ConvParameter))
REG_CACHE0(PrimType_CropAndResize, sizeof(CropAndResizeParameter))
REG_CACHE0(PrimType_Crop, sizeof(CropParameter))
REG_CACHE0(PrimType_CumSum, sizeof(CumSumParameter))
REG_CACHE0(PrimType_Conv2dTransposeFusion, sizeof(ConvParameter))
REG_CACHE0(PrimType_DepthToSpace, sizeof(DepthToSpaceParameter))
REG_CACHE0(PrimType_DetectionPostProcess, sizeof(DetectionPostProcessParameter))
REG_CACHE0(PrimType_DivFusion, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_DynamicQuant, sizeof(DynamicQuantParameter))
REG_CACHE0(PrimType_Eltwise, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_EmbeddingLookupFusion, sizeof(EmbeddingLookupParameter))
REG_CACHE0(PrimType_Erf, sizeof(OpParameter))
REG_CACHE0(PrimType_ExpFusion, sizeof(ExpParameter))
REG_CACHE0(PrimType_ExpandDims, sizeof(OpParameter))
REG_CACHE0(PrimType_Fill, sizeof(OpParameter))
REG_CACHE0(PrimType_Flatten, sizeof(FlattenParameter))
REG_CACHE0(PrimType_FullConnection, sizeof(MatMulParameter))
REG_CACHE0(PrimType_FusedBatchNorm, sizeof(BatchNormParameter))
REG_CACHE0(PrimType_GatherD, sizeof(GatherParameter))
REG_CACHE0(PrimType_GatherNd, sizeof(GatherNdParameter))
REG_CACHE0(PrimType_Gather, sizeof(GatherParameter))
REG_CACHE0(PrimType_GLU, sizeof(GluParameter))
REG_CACHE0(PrimType_GroupNormFusion, sizeof(GroupNormParameter))
REG_CACHE0(PrimType_GRU, sizeof(GruParameter))
REG_CACHE0(PrimType_InstanceNorm, sizeof(InstanceNormParameter))
REG_CACHE0(PrimType_InvertPermutation, sizeof(OpParameter))
REG_CACHE0(PrimType_IsFinite, sizeof(OpParameter))
REG_CACHE0(PrimType_L2NormalizeFusion, sizeof(L2NormParameter))
REG_CACHE0(PrimType_LayerNormFusion, sizeof(LayerNormParameter))
REG_CACHE0(PrimType_LinSpace, sizeof(OpParameter))
REG_CACHE0(PrimType_LRN, sizeof(LocalResponseNormParameter))
REG_CACHE0(PrimType_LogSoftmax, sizeof(SoftmaxParameter))
REG_CACHE0(PrimType_LSTM, sizeof(LstmParameter))
REG_CACHE0(PrimType_MatMulFusion, sizeof(MatMulParameter))
REG_CACHE0(PrimType_MulFusion, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_NLLLoss, sizeof(NLLLossParameter))
REG_CACHE0(PrimType_NLLLossGrad, sizeof(NLLLossParameter))
REG_CACHE0(PrimType_NonMaxSuppression, sizeof(NMSParameter))
REG_CACHE0(PrimType_NonZero, sizeof(OpParameter))
REG_CACHE0(PrimType_OneHot, sizeof(OneHotParameter))
REG_CACHE0(PrimType_OnesLike, sizeof(OpParameter))
REG_CACHE0(PrimType_PReLUFusion, sizeof(PReluParameter))
REG_CACHE0(PrimType_PadFusion, sizeof(PadParameter))
REG_CACHE0(PrimType_PartialFusion, sizeof(PartialParameter))
REG_CACHE0(PrimType_AvgPoolFusion, sizeof(PoolingParameter))
REG_CACHE0(PrimType_MaxPoolFusion, sizeof(PoolingParameter))
REG_CACHE0(PrimType_PowFusion, sizeof(PowerParameter))
REG_CACHE0(PrimType_PriorBox, sizeof(PriorBoxParameter))
REG_CACHE0(PrimType_QuantDTypeCast, sizeof(QuantDTypeCastParameter))
REG_CACHE0(PrimType_RaggedRange, sizeof(OpParameter))
REG_CACHE0(PrimType_RandomNormal, sizeof(RandomNormalParam))
REG_CACHE0(PrimType_RandomStandardNormal, sizeof(RandomNormalParam))
REG_CACHE0(PrimType_Range, sizeof(RangeParameter))
REG_CACHE0(PrimType_Rank, sizeof(OpParameter))
REG_CACHE0(PrimType_ReduceFusion, sizeof(ReduceParameter))
REG_CACHE0(PrimType_ReduceScatter, sizeof(ReduceScatterParameter))
REG_CACHE0(PrimType_Reshape, sizeof(ReshapeParameter))
REG_CACHE0(PrimType_Resize, sizeof(ResizeParameter))
REG_CACHE0(PrimType_ReverseV2, sizeof(ReverseParameter))
REG_CACHE0(PrimType_ReverseSequence, sizeof(ReverseSequenceParameter))
REG_CACHE0(PrimType_ROIPooling, sizeof(ROIPoolingParameter))
REG_CACHE0(PrimType_ScaleFusion, sizeof(ScaleParameter))
REG_CACHE0(PrimType_ScatterElements, sizeof(ScatterElementsParameter))
REG_CACHE0(PrimType_ScatterNd, sizeof(ScatterNDParameter))
REG_CACHE0(PrimType_ScatterNdUpdate, sizeof(ScatterNDParameter))
REG_CACHE0(PrimType_TensorScatterAdd, sizeof(ScatterNDParameter))
REG_CACHE0(PrimType_Select, sizeof(OpParameter))
REG_CACHE0(PrimType_Shape, sizeof(OpParameter))
REG_CACHE0(PrimType_Size, sizeof(OpParameter))
REG_CACHE0(PrimType_SliceFusion, sizeof(SliceParameter))
REG_CACHE0(PrimType_Softmax, sizeof(SoftmaxParameter))
REG_CACHE0(PrimType_SpaceToBatchND, sizeof(SpaceToBatchParameter))
REG_CACHE0(PrimType_SpaceToBatch, sizeof(SpaceToBatchParameter))
REG_CACHE0(PrimType_SpaceToDepth, sizeof(SpaceToDepthParameter))
REG_CACHE0(PrimType_SparseFillEmptyRows, sizeof(OpParameter))
REG_CACHE0(PrimType_SparseReshape, sizeof(OpParameter))
REG_CACHE0(PrimType_SparseSegmentSum, sizeof(OpParameter))
REG_CACHE0(PrimType_SparseToDense, sizeof(SparseToDenseParameter))
REG_CACHE0(PrimType_SplitWithOverlap, sizeof(SplitWithOverlapParameter))
REG_CACHE0(PrimType_Squeeze, sizeof(SqueezeParameter))
REG_CACHE0(PrimType_Stack, sizeof(StackParameter))
REG_CACHE0(PrimType_StridedSliceGrad, sizeof(StridedSliceParameter))
REG_CACHE0(PrimType_StridedSlice, sizeof(StridedSliceParameter))
REG_CACHE0(PrimType_SubFusion, sizeof(ArithmeticParameter))
REG_CACHE0(PrimType_TileFusion, sizeof(TileParameter))
REG_CACHE0(PrimType_TopKFusion, sizeof(TopkParameter))
REG_CACHE0(PrimType_Transpose, sizeof(TransposeParameter))
REG_CACHE0(PrimType_Tril, sizeof(TrilParameter))
REG_CACHE0(PrimType_Triu, sizeof(TriuParameter))
REG_CACHE0(PrimType_UniformReal, sizeof(RandomParam))
REG_CACHE0(PrimType_Unique, sizeof(UniqueParameter))
REG_CACHE0(PrimType_UnsortedSegmentSum, sizeof(OpParameter))
REG_CACHE0(PrimType_Unsqueeze, sizeof(UnSqueezeParameter))
REG_CACHE0(PrimType_Unstack, sizeof(UnstackParameter))
REG_CACHE0(PrimType_Where, sizeof(WhereParameter))
REG_CACHE1(PrimType_Split, SplitComputer, SplitCache);
}  // namespace cache
}  // namespace lite
}  // namespace mindspore
