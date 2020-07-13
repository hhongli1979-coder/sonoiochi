/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include <cmath>
#include "quantize_util.h"
#include "converter/common/converter_op_utils.h"
#include "converter/common/tensor_util.h"
#include "common/mslog.h"
#include "utils.h"
#include "converter/common/node_util.h"
#include "common/general_bitpacking.h"

using std::string;
using std::vector;

namespace mindspore {
namespace predict {
inline namespace quant {
const std::array<OpT, 4> QuantStrategy::mConvTypes = {
  {OpT_Conv2D, OpT_DeConv2D, OpT_DepthwiseConv2D, OpT_DeDepthwiseConv2D}};
const std::array<OpT, 4> QuantStrategy::mMulTypes = {{OpT_Mul, OpT_MatMul, OpT_BatchMatMul, OpT_FullConnection}};

QuantStrategy::QuantStrategy(size_t weightSize, size_t convWeightQuantChannelThreshold)
    : mWeightSize(weightSize), mConvWeightQuantChannelThreshold(convWeightQuantChannelThreshold) {}

bool QuantStrategy::CanConvOpQuantized(const SubGraphDefT &subGraph, const OpDefT &op) const {
  OpT type = GetOpType(op);
  auto find = std::find(mConvTypes.begin(), mConvTypes.end(), type);
  if (find == mConvTypes.end()) {
    return false;
  }
  const vector<uint32_t> inputIndexVec = op.inputIndex;
  if (inputIndexVec.size() < 2) {
    MS_LOGE("invalid conv's input tensors count!");
    return false;
  }
  TensorDefT *weight = subGraph.allTensors.at(inputIndexVec[1]).get();
  if (weight->refCount != MSCONST_WEIGHT_REFCOUNT) {
    MS_LOGE("invalid op's weight %d", weight->refCount);
    return false;
  }
  size_t shapeSize = GetShapeSize(*weight);
  if (shapeSize < mWeightSize) {
    return false;
  }
  if (weight->dims[1] <= mConvWeightQuantChannelThreshold) {
    return false;
  }
  return true;
}

bool QuantStrategy::CanOpPostQuantized(const SubGraphDefT &subGraph, const OpDefT &op) const {
  if (IsContain(GetUint8OpList(), op.attr.type)) {
      return true;
  }
  return false;
}

bool QuantStrategy::CanMulOpQuantized(const SubGraphDefT &subGraph, const OpDefT &op) const {
  OpT type = GetOpType(op);
  auto find = std::find(mMulTypes.begin(), mMulTypes.end(), type);
  if (find == mMulTypes.end()) {
    return false;
  }
  const vector<uint32_t> inputIndexVec = op.inputIndex;
  if (inputIndexVec.size() < 2) {
    MS_LOGE("invalid mul's input tensors count!");
    return false;
  }

  TensorDefT *weight = nullptr;
  auto input0 = subGraph.allTensors.at(inputIndexVec[0]).get();
  auto input1 = subGraph.allTensors.at(inputIndexVec[1]).get();

  if (input0 == nullptr || input1 == nullptr) {
    MS_LOGE("null pointer dereferencing.");
    return false;
  }

  if (input0->data.data() != nullptr) {
    weight = input0;
  } else if (input1->data.data() != nullptr) {
    weight = input1;
  } else {
    MS_LOGI("op's does not have weight");
    return false;
  }

  if (weight->refCount != MSCONST_WEIGHT_REFCOUNT) {
    MS_LOGI("op's weight refCount is: %d", weight->refCount);
    return false;
  }
  size_t shapeSize = GetShapeSize(*weight);
  if (shapeSize < mWeightSize) {
    return false;
  }
  return true;
}

void CalFakeNode(std::unique_ptr<TensorDefT> &inTensor) {
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(inTensor->dataType == DataType_DT_FLOAT);
  auto quantParam = GetTensorQuantParams(inTensor);
  if (quantParam == nullptr || !quantParam->inited) {
    MS_LOGW("tensor quantParam has not been inited");
    return;
  }

  float quantMin = quantParam->narrowRange ? 1 : 0;
  float quantMax = (1 << (unsigned int)(quantParam->numBits)) - 1;
  const float scale = quantParam->scale;
  const float nudgedMin = (quantMin - quantParam->zeroPoint) * scale;
  const float nudgedMax = (quantMax - quantParam->zeroPoint) * scale;
  // cal output
  float invNudgeScale = 1.0f / scale;
  void *inData = inTensor->data.data();
  if(inData == nullptr) {
    MS_LOGE("null pointer dereferencing.");
    return;
  }
  auto *data = static_cast<float *>(inData);
  for (size_t i = 0; i < GetShapeSize(*inTensor); i++) {
    float clamped = std::min(nudgedMax, std::max(nudgedMin, data[i]));
    float clampedShifted = clamped - nudgedMin;
    data[i] = std::round(clampedShifted * invNudgeScale) * scale + nudgedMin;
  }
}

STATUS CalQuantizationParams(std::unique_ptr<QuantParamT> &quantParam, double mMin, double mMax, bool narrowRange,
                             int numBits) {
  MS_ASSERT(quantParam != nullptr);
  if (mMin > 0.0f) {
    MS_LOGW("min(%f) is bigger then 0, set to 0, this may course low precision", mMin);
    mMin = 0.0f;
  }
  if (mMax < 0.0f) {
    MS_LOGE("max(%f) is smaller than 0, set to 0, this may course low precision", mMax);
    mMax = 0.0f;
  }
  if (mMin > mMax) {
    MS_LOGE("cal error while min(%f) > max(%f)", mMin, mMax);
    return RET_PARAM_INVALID;
  }
  if (mMin == mMax) {
    if (mMin != 0.0f) {
      MS_LOGE("min(%f) and max(%f) should both be zero if they are equal to each other", mMin, mMax);
      return RET_ERROR;
    }
    quantParam->inited = true;
    quantParam->min = mMin;
    quantParam->max = mMax;
    quantParam->scale = 0.0f;
    quantParam->zeroPoint = 0;
    quantParam->narrowRange = narrowRange;
    quantParam->numBits = numBits;
    return RET_OK;
  }
  int quantMin = narrowRange ? 1 : 0;
  int quantMax = (1 << (unsigned int)numBits) - 1;
  auto quantMinFloat = static_cast<double>(quantMin);
  auto quantMaxFloat = static_cast<double>(quantMax);
  double scale = (mMax - mMin) / (quantMaxFloat - quantMinFloat);
  const double zeroPointFromMin = quantMinFloat - mMin / scale;
  const double zeroPointFromMax = quantMaxFloat - mMax / scale;
  const double zpFromMinError = std::abs(quantMinFloat) + std::abs(mMin / scale);
  const double zpFromMaxError = std::abs(quantMaxFloat) + std::abs(mMax / scale);
  const double zpDouble = zpFromMinError < zpFromMaxError ? zeroPointFromMin : zeroPointFromMax;
  int zeroPoint;
  if (zpDouble < quantMinFloat) {
    zeroPoint = quantMin;
  } else if (zpDouble > quantMaxFloat) {
    zeroPoint = quantMax;
  } else {
    zeroPoint = static_cast<int32_t>(std::round(zpDouble));
  }
  // The zero point should always be in the range of quantized value,
  // [qmin, qmax].
  MS_ASSERT(zeroPoint >= quantMin);
  MS_ASSERT(zeroPoint <= quantMax);
  quantParam->inited = true;
  quantParam->min = mMin;
  quantParam->max = mMax;
  quantParam->scale = scale;
  quantParam->zeroPoint = zeroPoint;
  quantParam->narrowRange = narrowRange;
  quantParam->numBits = numBits;
  return RET_OK;
}

STATUS QuantFilter(uint32_t channels, TensorDefT *weight, QuantType quantType, size_t bitNum) {
  size_t shapeSize = GetShapeSize(*weight);
  if (channels == 0) {
    MS_LOGE("The Channels is zero!");
    return RET_ERROR;
  }
  size_t oneFilterSize = shapeSize / channels;
  const auto *rawDatas = reinterpret_cast<const float *>(weight->data.data());
  vector<uint8_t> qDatas(shapeSize);
  weight->quantParams.clear();
  for (uint32_t i = 0; i < channels; i++) {
    float min = 0;
    float max = 0;
    // find min and max
    for (uint32_t j = 0; j < oneFilterSize; j++) {
      min = std::min(min, rawDatas[j + i * oneFilterSize]);
      max = std::max(max, rawDatas[j + i * oneFilterSize]);
    }
    std::unique_ptr<QuantParamT> quantParam = std::unique_ptr<QuantParamT>(new QuantParamT);
    STATUS status = CalQuantizationParams(quantParam, min, max, false, bitNum);
    if (status != RET_OK) {
      MS_LOGE("CalQuantizationParams failed: %d", status);
      return status;
    }
    // update data and datatype
    for (uint32_t j = 0; j < oneFilterSize; j++) {
      float rawData = rawDatas[j + i * oneFilterSize];
      auto qData = QuantizeData<uint8_t>(rawData, quantParam.get());
      qDatas[j + i * oneFilterSize] = qData;
    }
    quantParam->numBits = bitNum;
    weight->quantParams.emplace_back(std::move(quantParam));
  }
  weight->data = std::move(qDatas);
  if (quantType == QuantType_WeightQuant) {
      PostBitPack(weight, bitNum);
  }
  weight->dataType = DataType_DT_UINT8;

  return RET_OK;
}

STATUS PostBitPack(TensorDefT *weight, size_t bitNum) {
    size_t shapeSize = GetShapeSize(*weight);
    auto *rawDatas = reinterpret_cast<uint8_t *>(weight->data.data());
    vector<uint8_t> qDatas(rawDatas, rawDatas + shapeSize);
    vector<uint8_t> qDatas_packed;
    if (bitNum < 8 && bitNum > 1) {
        BitPack weight_bitpack(bitNum);
        weight_bitpack.BitPacking(qDatas, qDatas_packed);
        weight->data = std::move(qDatas_packed);
    } else if (bitNum == 8) {
        weight->data = std::move(qDatas);
    } else {
        MS_LOGE("bitNum must be between 0 and 8 : %s!", bitNum);
        return RET_ERROR;
    }
}
}  // namespace quant
}  // namespace predict
}  // namespace mindspore
