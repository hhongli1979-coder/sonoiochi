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
#include "pooling.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "csrc/operator/cpu/uint8/maxPooling_uint8.h"
#include "csrc/operator/cpu/uint8/avgPooling_uint8.h"
#include "fp32/pooling_fp32.h"

namespace mindspore {
namespace predict_c {
#define kPoolingInputNum 1
#define kPoolInputTensorIndex 0
#define kPoolOutputTensorIndex 0

OpPooling::OpPooling(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpPooling");
  auto poolingParam = opDef.attr_as_Pooling();
  MS_ASSERT(poolingParam != nullptr);
  fmk = opDef.fmkType();
  global = poolingParam->global();
  windowW = poolingParam->windowW();
  windowH = poolingParam->windowH();
  format = poolingParam->format();
  padMode = poolingParam->padMode();
  padRight = poolingParam->padRight();
  padLeft = poolingParam->padLeft();
  padUp = poolingParam->padUp();
  padDown = poolingParam->padDown();
  strideW = poolingParam->strideW();
  strideH = poolingParam->strideH();
  poolingMode = poolingParam->poolingMode();
  roundMode = poolingParam->roundMode();
  quantType = opDef.quantType();
}

int OpPooling::TfPadding(int32_t inputWidth, int32_t inputHeight, int32_t &outputWidth, int32_t &outputHeight) {
  if (padMode == PadMode_SAME) {
    outputWidth = static_cast<int32_t>(ceil(float(inputWidth) / float(strideW)));
    outputHeight = static_cast<int32_t>(ceil(float(inputHeight) / float(strideH)));
  } else {
    outputWidth = static_cast<int32_t>(
      ceil((float(inputWidth) + float(padLeft) + float(padRight) - (float(windowW) - 1)) / float(strideW)));
    outputHeight = static_cast<int32_t>(
      ceil((float(inputHeight) + float(padUp) + float(padDown) - (float(windowH) - 1)) / float(strideH)));
  }
  return RET_OK;
}

int OpPooling::CaffePadding(int32_t inputWidth, int32_t inputHeight, int32_t &outputWidth, int32_t &outputHeight) {
  // todo check if pooling op support floor mode
  if (roundMode == RoundMode_FLOOR && false) {
    outputWidth =
      static_cast<int32_t>(floor(static_cast<float>(inputWidth + padLeft + padRight - windowW) / strideW) + 1);
    outputHeight =
      static_cast<int32_t>(floor(static_cast<float>(inputHeight + padUp + padDown - windowH) / strideH) + 1);
  } else if (roundMode == RoundMode_CEIL || true) {
    outputWidth =
      static_cast<int32_t>(ceil(static_cast<float>(inputWidth + padLeft + padRight - windowW) / strideW) + 1);
    outputHeight =
      static_cast<int32_t>(ceil(static_cast<float>(inputHeight + padUp + padDown - windowH) / strideH) + 1);
  } else {
    MS_LOGE("roundMode not support");
    return RET_ERROR;
  }

  if (padLeft > 0 || padUp > 0) {
    if ((outputWidth - 1) * strideW >= inputWidth + padLeft) {
      --outputWidth;
    }
    if ((outputHeight - 1) * strideH >= inputHeight + padUp) {
      --outputHeight;
    }
    if ((outputWidth - 1) * strideW >= inputWidth + padLeft) {
      MS_LOGE("In PoolingShapeInfer inner Error");
      return RET_ERROR;
    }
    if ((outputHeight - 1) * strideH >= inputHeight + padUp) {
      MS_LOGE("In PoolingShapeInfer inner Error");
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int OpPooling::OnnxPadding(int32_t inputWidth, int32_t inputHeight, int32_t &outputWidth, int32_t &outputHeight) {
  if (roundMode == RoundMode_FLOOR) {
    outputWidth = static_cast<int32_t>(floor(float(inputWidth + padLeft + padRight - windowW) / strideW + 1));
    outputHeight = static_cast<int32_t>(floor(float(inputHeight + padUp + padDown - windowH) / strideH + 1));
  } else if (roundMode == RoundMode_CEIL) {
    MS_LOGE("RoundMode_CEIL not support");
    return RET_ERROR;
  } else {
    MS_LOGE("OnnxPadding roundMode not support");
    return RET_ERROR;
  }
  return RET_OK;
}

int OpPooling::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kPoolingInputNum) {
    MS_LOGE("Pooling inputTensors size error, required: %d, actual: %zu", kPoolingInputNum, inputs.size());
    return RET_ERROR;
  }
  auto input = inputs[kPoolInputTensorIndex];
  int32_t inputWidth = input->Width();
  int32_t inputHeight = input->Height();
  int32_t inputChannel = input->Channel();
  int32_t inputBatch = input->Batch();

  if (global) {
    windowW = inputWidth;
    windowH = inputHeight;
  }

  if (quantType == QuantType_AwareTraining && poolingMode == PoolMode_MAX_POOLING) {
  } else {
    inputs.front()->SetFormat(Format_NC4HW4);
  }
  auto xShape = input->GetDims();

  int32_t outputWidth = 0;
  int32_t outputHeight = 0;
  int ret = RET_OK;
  switch (fmk) {
    case FmkType_TF:
    case FmkType_TFLITE:
      ret = TfPadding(inputWidth, inputHeight, outputWidth, outputHeight);
      break;
    case FmkType_CAFFE:
      ret = CaffePadding(inputWidth, inputHeight, outputWidth, outputHeight);
      break;
    case FmkType_ONNX:
      ret = OnnxPadding(inputWidth, inputHeight, outputWidth, outputHeight);
      break;
    default:
      MS_LOGE("Not support this framework.")
      ret = RET_ERROR;
  }
  outputs[kPoolOutputTensorIndex]->SetDataType(inputs.front()->GetDataType());
  outputs[kPoolOutputTensorIndex]->SetFormat(inputs.front()->GetFormat());

  int64_t  vec[] = {inputBatch, inputChannel, outputHeight, outputWidth};
  outputs[kPoolOutputTensorIndex]->SetDims(Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])));
  return ret;
}

MaxPoolingUint8 *CreateQuantMaxPooling(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                       const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<MaxPoolingUint8> op(new MaxPoolingUint8(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new MaxPoolingUint8 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("MaxPoolingUint8 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("MaxPoolingUint8 Init Failed");
    return nullptr;
  }
  return op.release();
}

AvgPoolingUint8 *CreateQuantAvgPooling(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                       const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<AvgPoolingUint8> op(new AvgPoolingUint8(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new AvgPoolingUint8 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("AvgPoolingUint8 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("AvgPoolingUint8 Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *PoolingCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  if (opDef.quantType() == QuantType_AwareTraining) {
    if (opDef.attr_as_Pooling()->poolingMode() == PoolMode_MAX_POOLING) {
      MS_LOGD("create quant-maxPooling op.");
      auto op = CreateQuantMaxPooling(inputs, outputs, opDef, ctx, desc);
      return op;
    } else {
      MS_LOGD("create quant-avgPooling op.");
      auto op = CreateQuantAvgPooling(inputs, outputs, opDef, ctx, desc);
      return op;
    }
  }

  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    MS_LOGD("Create fp32 pooling.");
    auto op = new (std::nothrow) PoolingFp32(inputs, outputs, opDef, ctx, desc);
    if (op == nullptr) {
      MS_LOGE("new pooling return nullptr");
      return nullptr;
    }
    auto ret = ((OpPooling *)op)->InferShape(inputs, outputs);
    if (ret != RET_OK) {
      MS_LOGE("OpPooling InferShape Failed");
      return nullptr;
    }
    ret = op->Init(inputs, outputs);
    if (ret != RET_OK) {
      MS_LOGE("OpPooling Init Failed");
      return nullptr;
    }
    return op;
  }

  return nullptr;
}

REG_OP(kCPU, OpT_Pooling, PoolingCreate)
}  // namespace predict_c
}  // namespace mindspore
