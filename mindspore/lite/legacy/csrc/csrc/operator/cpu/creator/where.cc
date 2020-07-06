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

#include "where.h"

namespace mindspore {
namespace predict_c {
OpWhere::OpWhere(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc) : OpBase(inputs, outputs, &opDef, ctx) {}

int OpWhere::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == 1 || inputs.size() == 3);
  MS_ASSERT(outputs.size() == 1);

  auto &outTensor = outputs.at(0);
  MS_ASSERT(outTensor != nullptr);

  if (inputs.size() == 1) {
    auto &inTensor = inputs.at(0);
    MS_ASSERT(inTensor != nullptr);

    int inElements = inTensor->GetElementSize();
    int inNDim = inTensor->GetNDim();

    // todo should be prune in runtime
    Vector<int64_t> outShape;
    outShape.push_back(inElements);
    outShape.push_back(inTensor->GetDims()[inNDim - 1]);

    outTensor->SetDims(outShape);
    outTensor->SetFormat(inTensor->GetFormat());
    outTensor->SetDataType(DataType_DT_INT32);
  } else {
    auto &condition = inputs.at(0);
    auto &tensorX = inputs.at(1);
    auto &tensorY = inputs.at(2);
    MS_ASSERT(condition != nullptr);
    MS_ASSERT(tensorX != nullptr);
    MS_ASSERT(tensorY != nullptr);

    auto conditionDims = condition->GetDims();
    auto tensorXDims = tensorX->GetDims();
    auto tensorYDims = tensorY->GetDims();
    MS_ASSERT(tensorXDims == tensorYDims);

    auto conditionLastIndex = condition->GetNDim() - 1;
    auto tensorXLastIndex = tensorX->GetNDim() - 1;
    int start = tensorXLastIndex - conditionLastIndex;

    for (int i = 0; i <= conditionLastIndex; i++) {
      MS_ASSERT(conditionDims[i] == tensorXDims[start + i]);
    }

    outTensor->SetDims(tensorXDims);
    outTensor->SetFormat(tensorX->GetFormat());
    outTensor->SetDataType(tensorX->GetDataType());
  }

  return RET_OK;
}

int OpWhere::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto outputTensor = outputs.at(0);
  auto outputPtr = static_cast<float *>(outputTensor->GetData());

  int inputNum = inputs.size();
  if (inputNum == 1) {
    // only condition pass in
    MS_LOGE("Not achieve now");
  } else {
    // condition, x, y
    auto condition = inputs.at(0);
    auto tensorX = inputs.at(1);
    auto tensorY = inputs.at(2);
    auto conditionDims = condition->GetDims();
    auto xDims = tensorX->GetDims();

    auto conPtr = static_cast<float *>(condition->GetData());
    auto xPtr = static_cast<float *>(tensorX->GetData());
    auto yPtr = static_cast<float *>(tensorY->GetData());

    auto tmp = (float *)malloc(tensorX->GetElementSize() * sizeof(float));
    (void)memcpy(tmp, conPtr, tensorX->GetElementSize() * sizeof(float));

    // broadcast condition tensor
    int conditionNDim = condition->GetNDim();
    int xNDim = tensorX->GetNDim();
    if (conditionNDim != xNDim) {
      MS_ASSERT(xNDim > conditionNDim);
      int diff = xNDim - conditionNDim;
      int outerSize = 1;
      for (int i = 0; i < diff; i++) outerSize *= xDims[i];

      int conEle = condition->GetElementSize();
      for (int i = 0; i < outerSize; i++) {
        (void)memcpy(tmp + i * conEle, conPtr, conEle * sizeof(uint8_t));
      }
    }

    // select data
    int totalSize = tensorX->GetElementSize();
    for (int i = 0; i < totalSize; i++) {
      if (tmp[i] == 1)
        outputPtr[i] = xPtr[i];
      else
        outputPtr[i] = yPtr[i];
    }
    free(tmp);
  }

  return RET_OK;
}

OpBase *OpWhereCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpWhere(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpWhere return nullptr");
    return nullptr;
  }

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpWhere InferShape Failed");
    return nullptr;
  }

  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpWhere Init Failed");
    return nullptr;
  }

  return op;
}

REG_OP(kCPU, OpT_Where, OpWhereCreate)
}  // namespace predict_c
}  // namespace mindspore
