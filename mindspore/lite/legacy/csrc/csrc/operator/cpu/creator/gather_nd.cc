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

#include "gather_nd.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpGatherNd::OpGatherNd(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                       const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpGatherNd");
}

int OpGatherNd::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                           const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto xShape = inputs[0]->GetDims();
  auto indicesShape = inputs[1]->GetDims();
  Vector<int64_t> outputShape;

  for (int i = 0; i < indicesShape.size() - 1; ++i) {
    outputShape.emplace_back(indicesShape[i]);
  }

  for (int i = indicesShape[indicesShape.size() - 1]; i < xShape.size(); i++) {
    outputShape.emplace_back(xShape[i]);
  }

  outputs[0]->SetDims(outputShape);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  return RET_OK;
}

template <typename T>
void OpGatherNd::DoGatherNd(Tensor *inTensor, Tensor *indicesTensor, Tensor *outTensor) {
  auto inputDims = inTensor->GetDims();
  auto indiceDims = indicesTensor->GetDims();

  auto inputData = reinterpret_cast<T *>(inTensor->GetData());
  auto indicesData = reinterpret_cast<int *>(indicesTensor->GetData());
  auto outputData = reinterpret_cast<T *>(outTensor->GetData());

  // compute
  auto strideNum = 1;
  auto innerStride = 1;
  for (int i = 0; i < indiceDims.size() - 1; ++i) {
    strideNum *= indiceDims[i];
  }
  auto indicesLastDim = indiceDims[indiceDims.size() - 1];
  Vector<int> dimsNum;

  dimsNum.resize(indicesLastDim);
  for (int i = indicesLastDim; i < inputDims.size(); ++i) {
    innerStride *= inputDims[i];
  }
  auto paramSize = 1;
  for (long inputDim : inputDims) {
    paramSize *= inputDim;
  }

  for (int i = 0; i < indicesLastDim; ++i) {
    dimsNum[i] = paramSize / inputDims[i];
    paramSize = dimsNum[i];
  }
  dimsNum.resize(indicesLastDim);

  for (int i = 0; i < strideNum; ++i) {
    int inputDataStride = 0;
    for (int j = 0; j < indicesLastDim; ++j) {
      inputDataStride += dimsNum[j] * indicesData[i * indicesLastDim + j];
    }
    (void)memcpy(outputData + i * innerStride, inputData + inputDataStride,
                    innerStride * sizeof(T));
  }
}

int OpGatherNd::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                        const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto inTensor = inputs[0];
  MS_ASSERT(inTensor != nullptr);

  auto indicesTensor = inputs[1];
  MS_ASSERT(inTensor != nullptr);

  auto outTensor = outputs[0];
  MS_ASSERT(outTensor != nullptr);

  // set data
  auto status = outTensor->MallocData();
  if (status != RET_OK) {
    MS_LOGE("OutTensor0 MallocData error: %d, nodeName: %s", status, name.c_str());
    return RET_ERROR;
  }

  switch (inTensor->GetDataType()) {
    case DataType_DT_UINT8: {
      DoGatherNd<uint8_t>(inTensor, indicesTensor, outTensor);
    } break;
    case DataType_DT_INT32: {
      DoGatherNd<int32_t>(inTensor, indicesTensor, outTensor);
    } break;
    case DataType_DT_FLOAT: {
      DoGatherNd<float>(inTensor, indicesTensor, outTensor);
    } break;
    case DataType_DT_INT8: {
      DoGatherNd<int8_t>(inTensor, indicesTensor, outTensor);
    } break;
    case DataType_DT_UINT32: {
      DoGatherNd<uint32_t>(inTensor, indicesTensor, outTensor);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", outTensor->GetDataType());
      return RET_ERROR;
    }
  }

  return RET_OK;
}

OpBase *GatherNdCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                       const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpGatherNd(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpGatherNd return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpGatherNd InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpGatherNd Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_GatherNd, GatherNdCreate)
}  // namespace predict_c
}  // namespace mindspore
