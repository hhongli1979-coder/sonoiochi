/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "frontend/operator/infer/primitive_infer_map.h"
#include <string>
#include <vector>
#include <set>
#include "abstract/abstract_function.h"
#include "abstract/ops/infer_functions.h"
#include "frontend/operator/infer/ops_front_infer_function.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace frontend::infer {
using abstract::PrimitiveEvalImplMap;
using abstract::StandardPrimitiveImplReg;
PrimitiveEvalImplMap *GetPrimitiveEvalMap() {
  using R = PrimitiveEvalImplMap::mapped_type;
  static PrimitiveEvalImplMap frontend_prim_eval_implement_map = {
    // Statements
    {prim::kPrimReturn, R{abstract::InferImplReturn, nullptr, true}},
    {prim::kPrimSwitch, R{abstract::InferImplSwitch, nullptr, true}},
    {prim::kPrimSwitchLayer, R{abstract::InferImplSwitchLayer, nullptr, true}},
    {prim::kPrimIs_, R{abstract::InferImplIs_, nullptr, true}},
    {prim::kPrimIsNot, R{abstract::InferImplIsNot, nullptr, true}},
    {prim::kPrimInDict, R{abstract::InferImplInDict, nullptr, true}},
    {prim::kPrimNotInDict, R{abstract::InferImplNotInDict, nullptr, true}},
    {prim::kPrimIsConsant, R{abstract::InferImplIsConstant, nullptr, true}},
    // Maths
    {prim::kPrimMatMul, R{abstract::InferImplMatMul, nullptr, true}},
    {prim::kPrimRealInner, R{abstract::InferImplReal, nullptr, true}},
    // Array
    {prim::kPrimArrayToScalar, R{abstract::InferImplArrayToScalar, nullptr, true}},
    {prim::kPrimBroadcastShape, R{abstract::InferImplBroadCastShape, nullptr, true}},
    {prim::kPrimUnique, R{abstract::InferImplUnique, nullptr, true}},
    {prim::kPrimUniqueGrad, R{abstract::InferImplUniqueGrad, nullptr, true}},
    {prim::kPrimEmbeddingLookup, R{abstract::InferImplEmbeddingLookup, nullptr, true}},
    {prim::kPrimUnsortedSegmentMax, R{abstract::InferImplUnsortedSegmentMax, nullptr, true}},
    {prim::kPrimUnsortedSegmentMin, R{abstract::InferImplUnsortedSegmentMin, nullptr, true}},
    {prim::kPrimScatterAdd, R{abstract::InferImplScatterAdd, nullptr, true}},
    {prim::kPrimScatterSub, R{abstract::InferImplScatterSub, nullptr, true}},
    {prim::kPrimSubAndFilter, R{abstract::InferImplSubAndFilter, nullptr, true}},
    {prim::kPrimMapCacheIdx, R{abstract::InferImplMapCacheIdx, nullptr, true}},
    {prim::kPrimDynamicAssign, R{abstract::InferImplDynamicAssign, nullptr, true}},
    {prim::kPrimCacheSwapTable, R{abstract::InferImplCacheSwapTable, nullptr, true}},
    {prim::kPrimUpdateCache, R{abstract::InferImplUpdateCache, nullptr, true}},
    {prim::kPrimComputeAccidentalHits, R{abstract::InferImplComputeAccidentalHits, nullptr, true}},
    {prim::kPrimPadAndShift, R{abstract::InferImplPadAndShift, nullptr, true}},
    {prim::kPrimMapUniform, R{abstract::InferImplMapUniform, nullptr, true}},
    {prim::kPrimSplit, R{abstract::InferImplSplit, nullptr, true}},
    {prim::kPrimSequenceMask, R{abstract::InferImplSequenceMask, nullptr, true}},
    {prim::kPrimTensorCopySlices, R{abstract::InferImplTensorCopySlices, nullptr, true}},
    {prim::kPrimFlattenConcat, R{abstract::InferImplFlattenConcat, nullptr, true}},
    {prim::kPrimOCRRecognitionPreHandle, R{abstract::InferImplOCRRecognitionPreHandle, nullptr, true}},
    // Structure
    {prim::kPrimMakeTuple, R{abstract::InferImplMakeTuple, nullptr, true}},
    {prim::kPrimMakeList, R{abstract::InferImplMakeList, nullptr, true}},
    {prim::kPrimMakeDict, R{abstract::InferImplMakeDict, nullptr, true}},
    {prim::kPrimMakeKeywordArg, R{abstract::InferImplMakeKwarg, nullptr, true}},
    {prim::kPrimExtractKeywordArg, R{abstract::InferImplExtractKwarg, nullptr, true}},
    {prim::kPrimTupleGetItem, R{abstract::InferImplTupleGetItem, nullptr, true}},
    {prim::kPrimListGetItem, R{abstract::InferImplListGetItem, nullptr, true}},
    {prim::kPrimTupleSetItem, R{abstract::InferImplTupleSetItem, nullptr, true}},
    {prim::kPrimListSetItem, R{abstract::InferImplListSetItem, nullptr, true}},
    {prim::kPrimDictGetItem, R{abstract::InferImplDictGetItem, nullptr, true}},
    {prim::kPrimDictSetItem, R{abstract::InferImplDictSetItem, nullptr, true}},
    {prim::kPrimDictGetKeys, R{abstract::InferImplDictGetKeys, nullptr, true}},
    {prim::kPrimDictGetValues, R{abstract::InferImplDictGetValues, nullptr, true}},
    {prim::kPrimDictItems, R{abstract::InferImplDictItems, nullptr, true}},
    {prim::kPrimTupleLen, R{abstract::InferImplTupleLen, nullptr, true}},
    {prim::kPrimListLen, R{abstract::InferImplListLen, nullptr, true}},
    {prim::kPrimArrayLen, R{abstract::InferImplArrayLen, nullptr, true}},
    // NN
    {prim::kPrimPooling, R{abstract::InferImplPooling, nullptr, true}},
    {prim::kPrimPoolingGrad, R{abstract::InferImplPoolingGrad, nullptr, true}},
    {prim::kPrimBatchNorm, R{abstract::InferImplBatchNorm, nullptr, true}},
    {prim::kPrimBpropCut, R{abstract::InferImplBpropCut, nullptr, true}},
    {prim::kPrimBiasDropoutAdd, R{abstract::InferImplBiasDropoutAdd, nullptr, true}},
    {prim::kPrimSparseApplyProximalAdagrad, R{abstract::InferImplSparseApplyProximalAdagrad, nullptr, true}},
    // Others
    {prim::kPrimIdentity, R{abstract::InferImplIdentity, nullptr, true}},
    {prim::kPrimLoad, R{abstract::InferImplLoad, nullptr, true}},
    {prim::kPrimMutable, R{abstract::InferImplMutable, nullptr, true}},
    // Set impl to null as it will use PartialEvaluator;
    {prim::kPrimPartial, R{nullptr, nullptr, true}},
    {prim::kPrimEnvironCreate, R{abstract::InferImplEnvironCreate, nullptr, true}},
    {prim::kPrimEnvironGet, R{abstract::InferImplEnvironGet, nullptr, true}},
    {prim::kPrimEnvironSet, R{abstract::InferImplEnvironSet, nullptr, true}},
    {prim::kPrimEnvironAdd, R{abstract::InferImplEnvironAdd, nullptr, true}},
    {prim::kPrimEnvironDestroyAll, R{abstract::InferImplEnvironDestroyAll, nullptr, true}},
    {prim::kPrimStateSetItem, R{abstract::InferImplStateSetItem, nullptr, true}},
    {prim::kPrimDepend, R{abstract::InferImplDepend, nullptr, true}},
    {prim::kPrimUpdateState, R{abstract::InferImplUpdateState, nullptr, true}},
    // Debug
    {prim::kPrimDebug, R{abstract::InferImplDebug, nullptr, true}},
    // RowTensor
    {prim::kPrimMakeRowTensor, R{abstract::InferImplMakeRowTensor, nullptr, true}},
    {prim::kPrimRowTensorGetValues, R{abstract::InferImplRowTensorGetValues, nullptr, true}},
    {prim::kPrimRowTensorGetIndices, R{abstract::InferImplRowTensorGetIndices, nullptr, true}},
    {prim::kPrimRowTensorGetDenseShape, R{abstract::InferImplRowTensorGetDenseShape, nullptr, true}},
    {prim::kPrimRowTensorAdd, R{abstract::InferImplRowTensorAdd, nullptr, false}},
    // MapTensor
    {prim::kPrimMapTensorGetDefaultValue, R{abstract::InferImplMapTensorGetDefaultValue, nullptr, true}},
    // Comm Ops
    {prim::kPrimAllSwap, R{abstract::InferImplAllSwap, nullptr, true}},
    {prim::kPrimMemCpyAsync, R{abstract::InferImplMemCpyAsync, nullptr, true}},
    {prim::kPrimFusedPushWeight, R{nullptr, nullptr, true}},
    {prim::kPrimFusedPullWeight, R{nullptr, nullptr, true}},
    // RL Ops
    {prim::kPrimTensorArrayStack, R{abstract::InferImplTensorArrayStack, nullptr, true}},
    {prim::kPrimKMeansCentroids, R{abstract::InferImplKMeansCentroids, nullptr, true}},
  };
  return &frontend_prim_eval_implement_map;
}

StandardPrimitiveImplReg GetPrimitiveInferImpl(const PrimitivePtr &primitive) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto iter = GetPrimitiveEvalMap()->find(primitive);
  if (iter == GetPrimitiveEvalMap()->end()) {
    return {nullptr, nullptr, false};
  }
  return iter->second;
}
}  // namespace frontend::infer
}  // namespace mindspore
