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

#include "concat.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "common/op_func_comm.h"
#include "csrc/operator/cpu/uint8/concat_uint8.h"
#include "csrc/operator/cpu/fp32/concat_fp32.h"

namespace mindspore {
namespace predict_c {
OpConcat::OpConcat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpConcat");
  concatQuantType = opDef.quantType();
  auto concatParam = opDef.attr_as_Concat();
  MS_ASSERT(concatParam != nullptr);
  axis = concatParam->axis();
  if (axis < 0) {
    axis += inputs.front()->GetNDim();
  }
  name = opDef.name()->data();
  fmk = opDef.fmkType();
}

int OpConcat::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (outputs.size() != kConcatOutputNum) {
    MS_LOGE("The number of output for concat must be %u", kConcatOutputNum);
    return RET_ERROR;
  }

  auto dataType = inputs.front()->GetDataType();
  auto format = inputs.front()->GetFormat();
  if (fmk == FmkType_TF) {
#if defined(FORMAT_TRANS)
    real_axis_ = (format == Format_NHWC) ? (axis) : (axisNhwcToNchw(axis));
#else
    real_axis_ = axis;
#endif
  } else if (fmk == FmkType_TFLITE) {
    real_axis_ = (format == Format_NHWC) ? (axis) : (axisNhwcToNchw(axis));
  } else {
    for (size_t i = 0; i < inputs.size(); i++) {
      Tensor* in_tensor = inputs[i];
      in_tensor->SetFormat(Format_NC4HW4);
    }
    real_axis_ = axis;
  }

  auto in0Shape = inputs.front()->GetDims();

  for (size_t i = 0; i < inputs.size(); i++) {
    Tensor* tensor = inputs[i];
    if (tensor == nullptr) {
      MS_LOGE("input is nullptr");
      return RET_ERROR;
    }
    if (tensor->GetDataType() != dataType) {
      MS_LOGE("All inputs of concat should have same dataType");
      return RET_ERROR;
    }
    if (tensor->GetNDim() != in0Shape.size()) {
      MS_LOGE("All inputs of concat should have same dimNumber");
      return RET_ERROR;
    }
  }

  Vector<int64_t> outputShape(in0Shape);
  long outputAxisDim = 0;
  for (size_t i = 0; i < inputs.size(); i++) {
    Tensor* tensor = inputs[i];
    for (size_t i = 0; i < in0Shape.size(); i++) {
      if (i == real_axis_) {
        outputAxisDim += tensor->GetDims()[i];
        continue;
      }
      if (tensor->GetDims()[i] != in0Shape.at(i)) {
        MS_LOGE("Concat should have same dim expect axis");
        return RET_ERROR;
      }
    }
  }

  outputShape[real_axis_] = outputAxisDim;
  outputs.front()->SetDims(outputShape);
  outputs.front()->SetFormat(inputs.front()->GetFormat());
  outputs.front()->SetDataType(dataType);
  return RET_OK;
}

int OpConcat::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(!inputs.empty());
  MS_ASSERT(outputs.size() == kConcatOutputNum);
  Tensor *outTensor = outputs.front();
  MS_ASSERT(outTensor != nullptr);

  MS_ASSERT(inputs.front() != nullptr);
  STATUS status = RET_OK;
  switch (inputs.front()->GetDataType()) {
    case DataType_DT_UINT8: {
      status = DoConcat<uint8_t>(inputs, outTensor, axis);
    } break;
    case DataType_DT_INT32: {
      status = DoConcat<int32_t>(inputs, outTensor, axis);
    } break;
    case DataType_DT_FLOAT: {
      status = DoConcat<float>(inputs, outTensor, axis);
    } break;
    case DataType_DT_FLOAT16: {
      status = DoConcat<int16_t>(inputs, outTensor, axis);
    } break;
    case DataType_DT_INT8: {
      status = DoConcat<int8_t>(inputs, outTensor, axis);
    } break;
    case DataType_DT_UINT32: {
      status = DoConcat<uint32_t>(inputs, outTensor, axis);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", inputs.front()->GetDataType());
      return RET_ERROR;
    }
  }
  if (status != RET_OK) {
    MS_LOGE("DoConcat error %d, node : %s", status, name.c_str());
    return status;
  }
  return RET_OK;
}

OpBase *CreateQuantConcat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ConcatUint8> op(new ConcatUint8(inputs, outputs, opDef, ctx, desc));
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("ConcatUint8 InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("ConcatUint8 init failed");
  }
  return op.release();
}

ConcatFp32 *CreateFp32Concat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ConcatFp32> op(new ConcatFp32(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new OpConcat fp32 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpConcat fp32 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpConcat fp32 Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *ConcatCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  if (opDef.quantType() == QuantType_AwareTraining) {
    MS_LOGD("create quant-concat op.");
    auto op = CreateQuantConcat(inputs, outputs, opDef, ctx, desc);
    return op;
  }

  if (inputs.front()->GetDataType() == DataType_DT_FLOAT) {
    MS_LOGD("create fp32-concat op.");
    auto op = CreateFp32Concat(inputs, outputs, opDef, ctx, desc);
    return op;
  }

  return nullptr;
}

REG_OP(kCPU, OpT_Concat, ConcatCreate)
}  // namespace predict_c
}  // namespace mindspore