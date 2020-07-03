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

#include <map>
#include "topk.h"

namespace mindspore {
namespace predict_c {
template <typename T>
OpTopK<T>::OpTopK(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                  const InnerContext *ctx, const OpDesc &desc) {
  auto topKParam = opDef.attr_as_TopK();
  MS_ASSERT(topKParam != nullptr);
  k = topKParam->k();
  sorted = topKParam->sorted();
}

template <typename T>
int OpTopK<T>::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != 1) {
    MS_LOGE("OpTopK should has %d inputs, actual : %zu", 1, inputs.size());
    return RET_ERROR;
  }
  auto &inTensor = inputs.at(0);
  MS_ASSERT(inTensor != nullptr);
  auto &outTensor1 = outputs.at(0);
  auto &outTensor2 = outputs.at(1);
  MS_ASSERT(outTensor1 != nullptr);
  MS_ASSERT(outTensor2 != nullptr);

  Vector<int64_t> outShape;
  auto inShape = inTensor->GetDims();
  for (int i = 0; i < inShape.size() - 1; i++) {
    outShape.push_back(inShape[i]);
  }
  outShape.push_back(k);

  outTensor1->SetDataType(inTensor->GetDataType());
  outTensor1->SetFormat(inTensor->GetFormat());
  outTensor1->SetDims(outShape);
  outTensor2->SetDataType(DataType_DT_INT32);
  outTensor2->SetFormat(inTensor->GetFormat());
  outTensor2->SetDims(outShape);

  return RET_OK;
}

//todo template
// template <typename T>
static bool AscendingComparator(std::pair<float, int> &ele1, std::pair<float, int> &ele2) {
  if (ele1.first < ele2.first) return true;
  if (ele1.first == ele2.first) {
    return ele1.second < ele2.second;
  }
  return false;
}

//todo template
// template <typename T, int>
static bool DescendingComparator(std::pair<float, int> &ele1, std::pair<float, int> &ele2) {
  if (ele1.first > ele2.first) return true;
  if (ele1.first == ele2.first) {
    return ele1.second > ele2.second;
  }
  return false;
}

template <typename T>
int OpTopK<T>::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto inputTensor = inputs.front();
  auto inputDims = inputs.at(0)->GetDims();
  int innerSize = inputDims[inputDims.size() - 1];
  int outerSize = 1;
  for (int i = 0; i < inputDims.size() - 1; i++) outerSize *= inputDims[i];
  auto outputTensor1 = outputs.at(0);
  auto outputTensor2 = outputs.at(1);

  //todo template
  auto inputPtr = static_cast<float *>(inputTensor->GetData());
  auto ourputPtr1 = static_cast<float *>(outputTensor1->GetData());
  auto ourputPtr2 = static_cast<int *>(outputTensor2->GetData());

  for (int i = 0; i < outerSize; i++) {
    Vector<std::pair<float, int>> topMap;
    auto inputData = inputPtr + i * innerSize;
    for (int j = 0; j < innerSize; j++) {
      topMap.emplace_back(std::make_pair((inputData + j)[0], j));
    }
    if (sorted) {
      std::sort(topMap.begin(), topMap.end(), DescendingComparator);
    } else {
      std::sort(topMap.begin(), topMap.end(), AscendingComparator);
    }
    topMap.resize(k);

    auto outputData1 = ourputPtr1 + i * k;
    auto outputData2 = ourputPtr2 + i * k;
    for (int m = 0; m < k; m++) {
      (outputData1 + m)[0] = topMap[m].first;
      (outputData2 + m)[0] = topMap[m].second;
    }
  }
  return RET_OK;
}

template <typename T>
OpBase *CreateTopK(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpTopK<T>(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpTopK return nullptr");
    return nullptr;
  }

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpTopK InferShape Failed");
    return nullptr;
  }

  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpTopK Init Failed");
    return nullptr;
  }

  return op;
}

OpBase *TopKCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  DataType dataType = inputs.at(0)->GetDataType();
  switch (dataType) {
    case DataType_DT_UINT8: {
      return CreateTopK<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_FLOAT: {
      return CreateTopK<float>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
}

REG_OP(kCPU, OpT_TopK, TopKCreate)
}  // namespace predict_c
}  // namespace mindspore
