/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#include "abstract/ops/infer_functions.h"
#include <algorithm>
#include <functional>
#include <iterator>
#include <numeric>
#include "abstract/abstract_value.h"

namespace mindspore {
namespace abstract {
PrimitiveEvalImplMap *GetDeprecatedPrimitiveEvalMap() {
  static PrimitiveEvalImplMap deprecated_infer_funcs;
  return &deprecated_infer_funcs;
};
REG_INFER_FUNC(Return)
REG_INFER_FUNC(Switch)
REG_INFER_FUNC(SwitchLayer)
REG_INFER_FUNC(Is_)
REG_INFER_FUNC(IsNot)
REG_INFER_FUNC(InDict)
REG_INFER_FUNC(NotInDict)
REG_INFER_FUNC(IsConstant)
REG_INFER_FUNC(Pooling)
REG_INFER_FUNC(PoolingGrad)
REG_INFER_FUNC(BatchNorm)
REG_INFER_FUNC(BiasAddGrad)
REG_INFER_FUNC(BpropCut)
REG_INFER_FUNC(Sqrt)
REG_INFER_FUNC(SqrtGrad)
REG_INFER_FUNC(ArrayToScalar)
REG_INFER_FUNC(BroadcastShape)
REG_INFER_FUNC(MakeTuple)
REG_INFER_FUNC(MakeList)
REG_INFER_FUNC(MakeDict)
REG_INFER_FUNC(UnsortedSegmentSum)
REG_INFER_FUNC(UnsortedSegmentMax)
REG_INFER_FUNC(UnsortedSegmentMin)
REG_INFER_FUNC(MakeKeywordArg)
REG_INFER_FUNC(ExtractKeywordArg)
REG_INFER_FUNC(TupleGetItem)
REG_INFER_FUNC(ListGetItem)
REG_INFER_FUNC(TupleSetItem)
REG_INFER_FUNC(ListSetItem)
REG_INFER_FUNC(DictGetItem)
REG_INFER_FUNC(DictSetItem)
REG_INFER_FUNC(DictGetKeys)
REG_INFER_FUNC(DictGetValues)
REG_INFER_FUNC(DictItems)
REG_INFER_FUNC(TupleLen)
REG_INFER_FUNC(ListLen)
REG_INFER_FUNC(ArrayLen)
REG_INFER_FUNC(Mutable)
REG_INFER_FUNC(Identity)
REG_INFER_FUNC(EnvironCreate)
REG_INFER_FUNC(EnvironGet)
REG_INFER_FUNC(EnvironSet)
REG_INFER_FUNC(EnvironAdd)
REG_INFER_FUNC(EnvironDestroyAll)
REG_INFER_FUNC(StateSetItem)
REG_INFER_FUNC(Depend)
REG_INFER_FUNC(UpdateState)
REG_INFER_FUNC(Debug)
REG_INFER_FUNC(MakeRowTensor)
REG_INFER_FUNC(RowTensorGetValues)
REG_INFER_FUNC(RowTensorGetIndices)
REG_INFER_FUNC(RowTensorGetDenseShape)
REG_INFER_FUNC(RowTensorAdd)
REG_INFER_FUNC(UniqueGrad)
REG_INFER_FUNC(Unique)
REG_INFER_FUNC(OCRRecognitionPreHandle)
REG_INFER_FUNC(ScatterAdd)
REG_INFER_FUNC(ScatterSub)
REG_INFER_FUNC(Div)
REG_INFER_FUNC(SubAndFilter)
REG_INFER_FUNC(MapCacheIdx)
REG_INFER_FUNC(CacheSwapTable)
REG_INFER_FUNC(UpdateCache)
REG_INFER_FUNC(ComputeAccidentalHits)
REG_INFER_FUNC(PadAndShift)
REG_INFER_FUNC(DynamicAssign)
REG_INFER_FUNC(SparseApplyProximalAdagrad)
REG_INFER_FUNC(AllSwap)
REG_INFER_FUNC(AllReduce)
REG_INFER_FUNC(ReduceScatter)
REG_INFER_FUNC(SGD)
REG_INFER_FUNC(MemCpyAsync)
REG_INFER_FUNC(EmbeddingLookup)
REG_INFER_FUNC(Minimum)
REG_INFER_FUNC(DivNoNan)
REG_INFER_FUNC(LinSpace)
REG_INFER_FUNC(Pad)
REG_INFER_FUNC(MapUniform)
REG_INFER_FUNC(Split)
REG_INFER_FUNC(SequenceMask)
REG_INFER_FUNC(Concat)
REG_INFER_FUNC(FlattenConcat)
REG_INFER_FUNC(MatMul)
REG_INFER_FUNC(Less)
REG_INFER_FUNC(Load)
REG_INFER_FUNC(TensorMove)
REG_INFER_FUNC(TensorCopySlices)
REG_INFER_FUNC(Real)
REG_INFER_FUNC(BiasDropoutAdd)
REG_INFER_FUNC(TensorArrayStack)
REG_INFER_FUNC(KMeansCentroids)
REG_INFER_FUNC(MapTensorGetDefaultValue)
REG_INFER_FUNC(MapTensorGetPermitFilterValue)
REG_INFER_FUNC(MapTensorGetEvictFilterValue)
REG_INFER_FUNC(Cast)
REG_INFER_FUNC(Broadcast)
REG_INFER_FUNC(AllGather)
REG_INFER_FUNC(Transpose)
REG_INFER_FUNC(ConcatOffset)
REG_INFER_FUNC(TransData)
REG_INFER_FUNC(AdamApplyOne)
REG_INFER_FUNC(AdamApplyOneWithDecay)
}  // namespace abstract
}  // namespace mindspore