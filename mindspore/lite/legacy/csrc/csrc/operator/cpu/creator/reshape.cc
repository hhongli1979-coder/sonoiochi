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

#include "reshape.h"
#include "csrc/op_registry.h"

#include "csrc/operator/cpu/uint8/reshape_uint8.h"

namespace mindspore {
namespace predict_c {
STATUS OpReshape::CalNewShape(const Tensor &inTensor, Vector<int64_t> &outShape) {
  size_t inShapeSize = 1;
  for (size_t i = 0 ; i < inTensor.GetDims().size(); i++) {
    inShapeSize *= inTensor.GetDims()[i];
  }

  int64_t inferIndex = -1;
  size_t outShapeSize = 1;
  for (size_t i = 0; i < outShape.size(); i++) {
    if (outShape.at(i) == -1) {
      if (inferIndex == -1) {
        inferIndex = i;
      } else {
        MS_LOGE("output shape should has no more than one dim which need infer");
        return RET_ERROR;
      }
    } else if (outShape.at(i) < 0) {
      MS_LOGE("output shape dim should be non-negative");
      return RET_ERROR;
    } else if (outShape.at(i) == 0) {
      outShape.at(i) = inTensor.GetDims().at(i);
      outShapeSize *= outShape.at(i);
    } else {
      outShapeSize *= outShape.at(i);
    }
  }

  if (inferIndex == -1 && outShapeSize != inShapeSize) {
    MS_LOGE("output shapeSize(%zu) should be equal to input shapeSize(%zu)", outShapeSize, inShapeSize);
    return RET_ERROR;
  }
  if (inferIndex != -1) {
    outShape.at(inferIndex) = inShapeSize / outShapeSize;
  }
  return RET_OK;
}

OpReshape::OpReshape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpReshape");
  auto reshapeParam = opDef.attr_as_Reshape();
  fmkType = opDef.fmkType();
  MS_ASSERT(reshapeParam != nullptr);
  shapeList.clear();
  if (reshapeParam->shape() != nullptr) {
    auto shapeV = reshapeParam->shape();
    if (shapeV != nullptr && shapeV->size() != 0) {
      for (auto iter = shapeV->begin(); iter != shapeV->end(); iter++) {
        shapeList.emplace_back(*iter);
      }
    }
  }
  name = opDef.name()->data();
}

int OpReshape::CheckInferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                               const Vector<mindspore::predict_c::Tensor *> &outputs) {
  if (shapeList.empty()) {
    if (inputs.size() != kReshapeInputNum2) {
      MS_LOGE("The number of input for reshape must be %u if reshape has no shape attribute", kReshapeInputNum2);
      return RET_ERROR;
    }
  } else {
    if (inputs.size() != kReshapeInputNum1) {
      MS_LOGE("The number of input for reshape must be %u if reshape has shape attribute", kReshapeInputNum1);
      return RET_ERROR;
    }
  }

  if (outputs.size() != kReshapeOutputNum) {
    MS_LOGE("The number of output for reshape must be %u", kReshapeOutputNum);
    return RET_ERROR;
  }

  return RET_OK;
}

void OpReshape::SetOutputAttr(const Vector<mindspore::predict_c::Tensor *> &inputs,
                              const Vector<mindspore::predict_c::Tensor *> &outputs,
                              Vector<int64_t> &outShape) {
  if (inputs.size() == kReshapeInputNum2) {
    outputs.front()->SetFormat(inputs.at(kReshapeInputTensorIndex1)->GetFormat());
  } else {
    outputs.front()->SetFormat(fmkType == FmkType_TF || fmkType == FmkType_TFLITE ? Format_NHWC : Format_NCHW);
  }
  outputs.front()->SetDims(outShape);
  outputs.front()->SetDataType(inputs.front()->GetDataType());
}

int OpReshape::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  /* check inputs outpus */
  CheckInferShape(inputs, outputs);

  /* calculate output shape corresponding to different data type*/
  Vector<int64_t> outShape;
  if (inputs.size() == kReshapeInputNum2) {
    auto shapeTensor = inputs.at(kReshapeInputTensorIndex1);
    auto shapeSize = shapeTensor->GetElementSize();
    MS_ASSERT(shapeTensor->GetData() != nullptr);
    switch (shapeTensor->GetDataType()) {
      case DataType_DT_INT8: {
        auto data = reinterpret_cast<int8_t *>(shapeTensor->GetData());
        for (size_t i = 0; i < shapeSize; i++) {
          outShape.push_back(data[i]);
        }
      } break;
      case DataType_DT_INT32: {
        auto data = reinterpret_cast<int32_t *>(shapeTensor->GetData());
        for (size_t i = 0; i < shapeSize; i++) {
          outShape.push_back(data[i]);
        }
      } break;
      case DataType_DT_FLOAT: {
        auto data = reinterpret_cast<float *>(shapeTensor->GetData());
        for (size_t i = 0; i < shapeSize; i++) {
          outShape.push_back(data[i]);
        }
      } break;
      case DataType_DT_UINT32: {
        auto data = reinterpret_cast<uint32_t *>(shapeTensor->GetData());
        for (size_t i = 0; i < shapeSize; i++) {
          outShape.push_back(data[i]);
        }
      } break;
      default: {
        MS_LOGE("Reshape weight tensor has unsupported dataType: %d", shapeTensor->GetDataType());
        return RET_ERROR;
      }
    }
  } else {
    for (size_t i = 0; i < shapeList.size(); i++) {
      outShape.emplace_back(shapeList[i]);
    }
  }

  auto status = CalNewShape(*(inputs.front()), outShape);
  if (status != RET_OK) {
    MS_LOGE("CalNewShape error: %d", status);
    return status;
  }

  /* set output attr */
  SetOutputAttr(inputs, outputs, outShape);

  return RET_OK;
}

int OpReshape::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT((shapeList.empty() && inputs.size() == kReshapeInputNum2) ||
            (!shapeList.empty() && inputs.size() == kReshapeInputNum1));
  MS_ASSERT(outputs.size() == kReshapeOutputNum);
  MS_ASSERT(outputs.front() != nullptr);

  Format executeFormat = Format_NCHW;
  PreExecute(inputs, outputs, executeFormat);
  (void)memcpy(outputs.front()->GetData(), inputs.front()->GetData(), inputs.front()->GetDataSize());
  PostExecute(inputs, outputs, executeFormat);
  return RET_OK;
}

OpBase *ReshapeCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpReshape(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpReshape return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpReshape InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpReshape Init Failed");
    return nullptr;
  }
  return op;
}

OpBase *CreateQuantReshape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ReshapeUint8> op(new ReshapeUint8(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new ReshapeUint8 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("ReshapeUint8 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("ReshapeUint8 Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *HWReshapeCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  if (opDef.quantType() == QuantType_AwareTraining) {
    MS_LOGD("create quant-reshape op.");
    auto op = CreateQuantReshape(inputs, outputs, opDef, ctx, desc);
    return op;
  }
  auto op = ReshapeCreate(inputs, outputs, opDef, ctx, desc);
  return op;
}
REG_OP(kCPU, OpT_Reshape, HWReshapeCreate)
}  // namespace predict_c
}  // namespace mindspore
