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
#include <cmath>
#include <mindspore/lite/src/anf_importer/primitive_value.h>
#include "quantize_util.h"
#include "general_bitpacking.h"
#include "mindspore/lite/common/utils.h"

using std::string;
using std::vector;

namespace mindspore {
namespace lite {
namespace quant {
const std::array<std::string, 4> QuantStrategy::mConvTypes = {
  {"Conv2D", "DeConv2D", "DepthwiseConv2D", "DeDepthwiseConv2D"}};
const std::array<std::string, 4> QuantStrategy::mMulTypes = {{"Mul", "MatMul", "BatchMatMul", "FullConnection"}};

QuantStrategy::QuantStrategy(size_t weightSize, size_t convWeightQuantChannelThreshold)
    : mWeightSize(weightSize), mConvWeightQuantChannelThreshold(convWeightQuantChannelThreshold) {}

bool QuantStrategy::CanConvOpQuantized(AnfNodePtr &node) const {
  if (!node->isa<mindspore::CNode>()) {
    return false;
  }

  auto cnode = node->cast<CNodePtr>();
  size_t i = 0;
  for (i = 0; i < mMulTypes.size(); i++) {
    if (cnode->IsApply(std::make_shared<mindspore::Primitive>(mMulTypes[i]))) {
      break;
    }
  }
  if (i == mMulTypes.size()) {
    return false;
  }
  if (cnode->size() < 3) {
    MS_LOG(ERROR) << "invalid conv's input tensors count!";
    return false;
  }
  
  /*
  TensorDefT *weight = subGraph.allTensors.at(inputIndexVec[1]).get();
  if (weight->refCount != MSCONST_WEIGHT_REFCOUNT) {
    MS_LOGE("invalid op's weight %d", weight->refCount);
    return false;
  }*/

  auto weight_shape = dyn_cast<mindspore::abstract::Shape>(cnode->input(1)->Shape());
  size_t shapeSize = 1;
  for (auto dim : weight_shape->shape()) {
    shapeSize = shapeSize * dim;
  }
  if (shapeSize < mWeightSize) {
    MS_LOG(ERROR) << "shapeSize Invalid!" << shapeSize;
    return false;
  }
  if (weight_shape->shape()[1] <= mConvWeightQuantChannelThreshold) {
    MS_LOG(ERROR) << "channel less mConvWeightQuantChannelThreshold!" << weight_shape->shape()[1];
    return false;
  }

  return true;
}

bool QuantStrategy::CanOpPostQuantized(AnfNodePtr &node) const {
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = std::dynamic_pointer_cast<CNode>(node);
  auto primitive_value = GetValueNode<std::shared_ptr<PrimitiveValue>>(cnode->input(0));
  if (primitive_value == nullptr) {
    MS_LOG(ERROR) << "Primitive_value is nullptr";
    return false;
  }

  auto *lite_primitive = primitive_value->GetPrimitive();
  if (lite_primitive == nullptr) {
    MS_LOG(ERROR) << "Primitive in primitive_value is nullptr";
    return false;
  }
  auto *schema_primitive = lite_primitive->Value();
  MS_LOG(INFO) << "Primitive type: " << schema_primitive->value_type();
  static const std::vector<schema::PrimitiveType> uint8OpList = {
    schema::PrimitiveType_Nchw2Nhwc,       schema::PrimitiveType_Nhwc2Nchw, schema::PrimitiveType_Conv2D,
    schema::PrimitiveType_DepthwiseConv2D, schema::PrimitiveType_Add,       schema::PrimitiveType_Pooling,
    schema::PrimitiveType_Concat,          schema::PrimitiveType_SoftMax,   schema::PrimitiveType_Reshape,
    schema::PrimitiveType_Activation};
  return IsContain(uint8OpList, schema_primitive->value_type());
}

bool QuantStrategy::CanMulOpQuantized(AnfNodePtr &node) const {
  if (!node->isa<CNode>()) {
    return false;
  }

  auto cnode = node->cast<CNodePtr>();
  size_t i = 0;
  for (i = 0; i < mMulTypes.size(); i++) {
    if (cnode->IsApply(std::make_shared<mindspore::Primitive>(mMulTypes[i]))) {
      break;
    }
  }
  if (i == mMulTypes.size()) {
    return false;
  }
  if (cnode->size() < 3) {
    MS_LOG(ERROR) << "node input invalid!";
    return false;
  }
  
  /*
  TensorDefT *weight = subGraph.allTensors.at(inputIndexVec[1]).get();
  if (weight->refCount != MSCONST_WEIGHT_REFCOUNT) {
    MS_LOGE("invalid op's weight %d", weight->refCount);
    return false;
  }*/
  if (cnode->input(1) == nullptr || cnode->input(2) == nullptr) {
    MS_LOG(ERROR) << "cnode input is nullptr!";
    return false;
  }

  auto weightShape = dyn_cast<mindspore::abstract::Shape>(cnode->input(1)->Shape());
  size_t shapeSize = 1;
  for (auto dim : weightShape->shape()) {
    shapeSize = shapeSize * dim;
  }
  if (shapeSize < mWeightSize) {
    MS_LOG(ERROR) << "shapeSize is invalid!";
    return false;
  }

  return true;
}

void CalFakeNode(AnfNodePtr &inTensor) {
  // MS_ASSERT(inTensor != nullptr);
  // MS_ASSERT(inTensor->dataType == DataType_DT_FLOAT);
  // auto quantParam = GetTensorQuantParams(inTensor);
  // if (quantParam == nullptr || !quantParam->inited) {
  //   MS_LOGW("tensor quantParam has not been inited");
  //   return;
  // }

  // float quantMin = quantParam->narrowRange ? 1 : 0;
  // float quantMax = (1 << (unsigned int)(quantParam->numBits)) - 1;
  // const float scale = quantParam->scale;
  // const float nudgedMin = (quantMin - quantParam->zeroPoint) * scale;
  // const float nudgedMax = (quantMax - quantParam->zeroPoint) * scale;
  // // cal output
  // float invNudgeScale = 1.0f / scale;
  // void *inData = inTensor->data.data();
  // if(inData == nullptr) {
  //   MS_LOGE("null pointer dereferencing.");
  //   return;
  // }
  // auto *data = static_cast<float *>(inData);
  // for (size_t i = 0; i < GetShapeSize(*inTensor); i++) {
  //   float clamped = std::min(nudgedMax, std::max(nudgedMin, data[i]));
  //   float clampedShifted = clamped - nudgedMin;
  //   data[i] = std::round(clampedShifted * invNudgeScale) * scale + nudgedMin;
  // }
}

STATUS CalQuantizationParams(std::unique_ptr<AnfQuantParam> &quantParam, double mMin, double mMax, bool narrowRange,
                             int numBits) {
  MS_ASSERT(quantParam != nullptr);
  if (mMin > 0.0f) {
    MS_LOG(ERROR) <<"min "<< mMin<<" is bigger then 0, set to 0, this may course low precision";
    mMin = 0.0f;
  }
  if (mMax < 0.0f) {
    MS_LOG(ERROR) <<"mMax "<< mMax<<" is smaller than 0, set to 0, this may course low precision";
    mMax = 0.0f;
  }
  if (mMin > mMax) {
    MS_LOG(ERROR) << "cal error while min" << mMin << ">" << mMax;
    return RET_PARAM_INVALID;
  }
  if (mMin == mMax) {
    if (mMin != 0.0f) {
      MS_LOG(ERROR) << "min and max should both be zero if they are equal to each other";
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

STATUS QuantFilter(ParamValueLitePtr &weightPtr, QuantType quantType, size_t bitNum) {
  uint32_t channels = weightPtr->tensor_shape()[1];
  if (channels == 0) {
    return RET_ERROR;
  }

  size_t shapeSize = weightPtr->tensor_shape_size();
  size_t oneFilterSize = shapeSize / channels;
  auto *rawDatas = reinterpret_cast<const float *>(weightPtr->tensor_addr());

  weightPtr->quant_param().clear();
  vector<uint8_t> qDatas(shapeSize);
  for (uint32_t i = 0; i < channels; i++) {
    float min = 0;
    float max = 0;
    // find min and max
    for (uint32_t j = 0; j < oneFilterSize; j++) {
      min = std::min(min, rawDatas[j + i * oneFilterSize]);
      max = std::max(max, rawDatas[j + i * oneFilterSize]);
    }
    std::unique_ptr<AnfQuantParam> quantParam = std::unique_ptr<AnfQuantParam>(new AnfQuantParam);
    STATUS status = CalQuantizationParams(quantParam, min, max, false, bitNum);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "CalQuantizationParams failed" << status;
      return status;
    }
    // update data and datatype
    for (uint32_t j = 0; j < oneFilterSize; j++) {
      float rawData = rawDatas[j + i * oneFilterSize];
      auto qData = QuantizeData<uint8_t>(rawData, quantParam.get());
      qDatas[j + i * oneFilterSize] = qData;
    }

    weightPtr->set_quant_param(quantParam);
  }
  auto ret = memcpy_s(const_cast<float*>(rawDatas), weightPtr->tensor_size(), qDatas.data(), shapeSize * sizeof(uint8_t));
  if (ret != EOK) {
    MS_LOG(ERROR) << "memcpy error: " << ret;
    return RET_ERROR;
  }
  if (quantType == QuantType_WeightQuant) {
      PostBitPack(const_cast<float*>(rawDatas), shapeSize, bitNum);
  }
  weightPtr->set_tensor_type(kNumberTypeUInt8);
  weightPtr->set_tensor_size(shapeSize * sizeof(uint8_t));
  return RET_OK;  
}

STATUS PostBitPack(float *weight, size_t shapeSize, size_t bitNum) {
    auto *rawDatas = reinterpret_cast<uint8_t *>(weight);
    vector<uint8_t> qDatas(rawDatas, rawDatas + shapeSize);
    vector<uint8_t> qDatas_packed;
    if (bitNum < 8 && bitNum > 1) {
        BitPack weight_bitpack(bitNum);
        weight_bitpack.BitPacking(qDatas, qDatas_packed);
        if (0 != memcpy_s(rawDatas, shapeSize, &qDatas_packed[0], shapeSize)) {
          MS_LOG(ERROR) << "PostBitPack memcpy_s qDatas_packed failed";
          return RET_ERROR;
        }
    } else if (bitNum == 8) {
        if (0 != memcpy_s(rawDatas, shapeSize, &qDatas[0], shapeSize)) {
          MS_LOG(ERROR) << "PostBitPack memcpy_s qDatas failed";
          return RET_ERROR;
        }
    } else {
        MS_LOG(ERROR) << "bitNum must be between 0 and 8 : " << bitNum;
        return RET_ERROR;
    }

    return RET_OK;
}
}  // namespace quant
}  // namespace lite
}  // namespace mindspore
