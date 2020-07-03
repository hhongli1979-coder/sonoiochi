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

#include "gather.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpGather::OpGather(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpGather");
  name = opDef.name()->data();
  auto param = opDef.attr_as_Gather();
  axis = param->axis();
  batchDim = param->batchDims();
}

void static GetIndiceData(const Tensor *indicesTensor, std::unique_ptr<int[]> &indicesData) {
  switch (indicesTensor->GetDataType()) {
    case DataType_DT_FLOAT: {
      auto originIndicesData = reinterpret_cast<float *>(indicesTensor->GetData());
      for (int i = 0; i < indicesTensor->GetElementSize(); ++i) {
        indicesData[i] = (int)originIndicesData[i];
      }
    } break;
    case DataType_DT_INT32: {
      auto originIndicesData = reinterpret_cast<int *>(indicesTensor->GetData());
      for (int i = 0; i < indicesTensor->GetElementSize(); ++i) {
        indicesData[i] = (int)originIndicesData[i];
      }
    } break;
    case DataType_DT_UINT8: {
      auto originIndicesData = reinterpret_cast<uint8_t *>(indicesTensor->GetData());
      for (int i = 0; i < indicesTensor->GetElementSize(); ++i) {
        indicesData[i] = (int)originIndicesData[i];
      }
    } break;
    case DataType_DT_INT8: {
      auto originIndicesData = reinterpret_cast<int8_t *>(indicesTensor->GetData());
      for (int i = 0; i < indicesTensor->GetElementSize(); ++i) {
        indicesData[i] = (int)originIndicesData[i];
      }
    } break;
    default: {
      auto originIndicesData = reinterpret_cast<float *>(indicesTensor->GetData());
      for (int i = 0; i < indicesTensor->GetElementSize(); ++i) {
        indicesData[i] = (int)originIndicesData[i];
      }
    }
  }
}

template <typename T>
STATUS OpGather::DoGather(Tensor *inTensor, Tensor *indicesTensor, Tensor *outTensor) {
  auto inputDims = inTensor->GetDims();
  auto indiceDims = indicesTensor->GetDims();
  auto indiceElementSize = indicesTensor->GetElementSize();

  auto inputData = reinterpret_cast<T *>(inTensor->GetData());
  auto outputData = reinterpret_cast<T *>(outTensor->GetData());

  std::unique_ptr<int[]> indicesData(new int[indicesTensor->GetElementSize()]);
  GetIndiceData(indicesTensor, indicesData);

  for (int i = 0; i < indiceElementSize; ++i) {
    if (indicesData[i] > inTensor->GetDims()[axis] - 1) {
#if defined(__arm__)
      MS_LOGE("indiceData: %d is not in [0, %lld]", indicesData[i], inTensor->GetDims()[axis] - 1);
#else
      MS_LOGE("indiceData: %d is not in [0, %ld]", indicesData[i], inTensor->GetDims()[axis] - 1);
#endif
      return RET_ERROR;
    }
  }

  // compute
  auto innerStride = 1;
  for (int i = axis + 1; i < inputDims.size(); ++i) {
    innerStride *= inputDims[i];
  }

  if (axis == 0) {
    auto firstDimStride = inTensor->Stride(0);
    for (int i = 0; i < indiceElementSize; ++i) {
      auto inputDataStride = indicesData[i] * firstDimStride;
      auto outIter = i * innerStride;
      (void)memcpy(outputData + outIter, inputData + inputDataStride,
                      innerStride * sizeof(T));
    }
  } else if (axis == 1) {
    auto firstDimStride = inTensor->Stride(0);
    auto secondDimStride = inTensor->Stride(1);
    int outNum = 0;
    for (int i = 0; i < inputDims[0]; ++i) {
      for (int j = 0; j < indiceElementSize; ++j) {
        auto inputDataStride = i * firstDimStride + indicesData[j] * secondDimStride;
        memcpy(outputData + outNum * innerStride, inputData + inputDataStride, innerStride * sizeof(T));
        outNum++;
      }
    }
  } else if (axis == 2) {
    int outNum = 0;
    auto firstDimStride = inTensor->Stride(0);
    auto secondDimStride = inTensor->Stride(1);
    for (int i = 0; i < inputDims[0]; ++i) {
      for (int j = 0; j < inputDims[1]; ++j) {
        for (int k = 0; k < indiceElementSize; ++k) {
          auto inputDataStride = i * firstDimStride + j * secondDimStride + indicesData[k] * innerStride;
          (void)memcpy(outputData + outNum * innerStride, inputData + inputDataStride,
                          innerStride * sizeof(T));
          outNum++;
        }
      }
    }
  } else if (axis == 3) {
    int outNum = 0;
    auto firstDimStride = inTensor->Stride(0);
    auto secondDimStride = inTensor->Stride(1);
    auto thirdDimStride = inTensor->Stride(2);
    for (int i = 0; i < inputDims[0]; ++i) {
      for (int j = 0; j < inputDims[1]; ++j) {
        for (int k = 0; k < inputDims[2]; ++k) {
          for (int m = 0; m < indiceElementSize; ++m) {
            auto inputDataStride =
              i * firstDimStride + j * secondDimStride + k * thirdDimStride + indicesData[m] * innerStride;
            (void)memcpy(outputData + outNum * innerStride, inputData + inputDataStride,
                            innerStride * sizeof(T));
            outNum++;
          }
        }
      }
    }
  }
  return RET_OK;
}

int OpGather::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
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
      status = DoGather<uint8_t>(inTensor, indicesTensor, outTensor);
      if (status != RET_OK) {
        MS_LOGE("DoGather failed, ret: %d", status);
        return status;
      }
    } break;
    case DataType_DT_INT32: {
      status = DoGather<int32_t>(inTensor, indicesTensor, outTensor);
      if (status != RET_OK) {
        MS_LOGE("DoGather failed, ret: %d", status);
        return status;
      }
    } break;
    case DataType_DT_FLOAT: {
      status = DoGather<float>(inTensor, indicesTensor, outTensor);
      if (status != RET_OK) {
        MS_LOGE("DoGather failed, ret: %d", status);
        return status;
      }
    } break;
    case DataType_DT_INT8: {
      status = DoGather<int8_t>(inTensor, indicesTensor, outTensor);
      if (status != RET_OK) {
        MS_LOGE("DoGather failed, ret: %d", status);
        return status;
      }
    } break;
    case DataType_DT_UINT32: {
      status = DoGather<uint32_t>(inTensor, indicesTensor, outTensor);
      if (status != RET_OK) {
        MS_LOGE("DoGather failed, ret: %d", status);
        return status;
      }
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", outTensor->GetDataType());
      return RET_ERROR;
    }
  }

  return RET_OK;
}

int OpGather::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != inputNum) {
    MS_LOGE("Op Gather should have %zd input, not %d", inputs.size(), inputNum);
    return RET_ERROR;
  }
  auto inTensor = inputs[0];
  auto indicesTensor = inputs[1];

  auto inputRank = inTensor->GetNDim();
  if (inputRank < axis + 1) {
    MS_LOGE("inputs[0]'s rank is less than axis + 1, inputs[0]'s rank is: %d, axis is: %d", inputRank, axis);
    return RET_ERROR;
  }

  if (batchDim != 0) {
    MS_LOGE("batchDim %d != 0, which is not support", batchDim);
    return RET_ERROR;
  }

  auto indicesRank = indicesTensor->GetNDim();
  if (indicesRank < batchDim + 1) {
    MS_LOGE("inputs[1]'s rank is less than batchDim + 1, inputs[1]'s rank is: %d, batchDim is: %d", indicesRank,
            batchDim);
    return RET_ERROR;
  }

  Vector<int64_t> indiceDims{};
  for (int i = batchDim; i < indicesTensor->GetNDim(); ++i) {
    indiceDims.push_back(indicesTensor->GetDims()[i]);
  }

  auto inputDims = inTensor->GetDims();
  Vector<int64_t> outputDims{inputDims};

  outputDims.erase(outputDims.begin() + axis);

  for (int i = 0; i < indiceDims.size(); ++i) {
    outputDims.insert(outputDims.begin() + axis + i, indiceDims[i]);
  }

  outputs[0]->SetDims(outputDims);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  outputs[0]->SetDataType(inputs[0]->GetDataType());

  return RET_OK;
}

OpBase *GatherCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpGather(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpGather return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpGather InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpGather Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Gather, GatherCreate)
}  // namespace predict_c
}  // namespace mindspore
