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

#include "stack.h"
#include "csrc/op_common.h"

namespace mindspore {
namespace predict_c {
OpStack::OpStack(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpStackFloat32");
  auto param = opDef.attr_as_Stack();
  MS_ASSERT(param != nullptr);
  axis = param->axis();
  n = param->n();
  name = opDef.name()->data();
}

int OpStack::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                  const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpStack::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                     const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == n);
  MS_ASSERT(outputs.size() == kStackOutputNum);
  MS_ASSERT(n >= 1);
  MS_ASSERT(inputs.front() != nullptr);
  auto outTensor = outputs.front();
  MS_ASSERT(outTensor != nullptr);

  auto inShape = inputs.front()->GetDims();
  // todo(00500767) do Special for openclose
  if (inShape.empty()) {
    inShape.emplace_back(1);
  }

  this->inStrides = ComputeStrides(inShape);
  Vector<void *> inDatas;
  for (size_t i = 0; i < inputs.size(); i++) {
    Tensor* inputTensor = inputs[i];
    MS_ASSERT(inputTensor != nullptr);
    void *inData = inputTensor->GetData();
    MS_ASSERT(inData != nullptr);
    inDatas.emplace_back(inData);
  }
  void *outData = outTensor->GetData();
  MS_ASSERT(outData != nullptr);
  size_t inShapeSize = 1;
  for (size_t i = 0;  i < inShape.size(); i++) {
    inShapeSize *= inShape[i];
  }
  STATUS status = RET_OK;
  switch (outTensor->GetDataType()) {
    case DataType_DT_UINT8: {
      status = DoStack<uint8_t>(inDatas, outData, inShapeSize);
    } break;
    case DataType_DT_INT32: {
      status = DoStack<int32_t>(inDatas, outData, inShapeSize);
    } break;
    case DataType_DT_FLOAT: {
      status = DoStack<float>(inDatas, outData, inShapeSize);
    } break;
    case DataType_DT_FLOAT16: {
      status = DoStack<int16_t>(inDatas, outData, inShapeSize);
    } break;
    case DataType_DT_INT8: {
      status = DoStack<int8_t>(inDatas, outData, inShapeSize);
    } break;
    case DataType_DT_UINT32: {
      status = DoStack<uint32_t>(inDatas, outData, inShapeSize);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", outTensor->GetDataType());
      return RET_ERROR;
    }
  }
  if (status != RET_OK) {
    MS_LOGE("DoStack failed %d", status);
    return status;
  }
  return RET_OK;
}

int OpStack::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                        const Vector<mindspore::predict_c::Tensor *> &outputs) {
  if (inputs.size() != n) {
    MS_LOGE("In StackShapeInfer input numbers should be equal to attr N.");
    return RET_ERROR;
  }
  if (outputs.size() != kStackOutputNum) {
    MS_LOGE("The number of output for stack must be %u, node : %s", kStackOutputNum, name.c_str());
    return RET_ERROR;
  }
  MS_ASSERT(n >= 1);
  MS_ASSERT(inputs.front() != nullptr);

  auto dataType = inputs.front()->GetDataType();
  auto inShape = inputs.front()->GetDims();
  // todo(00500767) do Special for openclose
  if (inShape.empty()) {
    inShape.emplace_back(1);
  }
  auto format = inputs.front()->GetFormat();
  axis = axis < 0 ? axis + inShape.size() : axis;
  if (axis > inShape.size()) {
    MS_LOGE("In StackShapeInfer axis is not valid, axis: %d, inputShape.size(): %zu", axis, inShape.size());
    return RET_ERROR;
  }
  for (size_t i = 0; i < inputs.size(); i++) {
    Tensor* inTensor = inputs[i];
    MS_ASSERT(inTensor != nullptr);
    if (inTensor->GetDataType() != dataType) {
      MS_LOGE("All input should have same DataType, node : %s", name.c_str());
      return RET_ERROR;
    }
    if (inTensor->GetFormat() != format) {
      MS_LOGE("All input should have same Format, node : %s", name.c_str());
      return RET_ERROR;
    }
    // todo(00500767) do Special for openclose
    auto shape = inTensor->GetDims();
    if (shape.empty()) {
      shape.emplace_back(1);
    }
    if (shape != inShape) {
      MS_LOGE("All input should have same shape, node : %s", name.c_str());
      return RET_ERROR;
    }
  }

  auto outShape = inShape;
  outShape.insert(outShape[axis], n);
  MS_ASSERT(outputs.front() != nullptr);
  outputs.front()->SetDims(outShape);
  outputs.front()->SetFormat(format);
  outputs.front()->SetDataType(dataType);
  // todo(00500767) do Special for openclose
  auto status = outputs.front()->MallocData();
  if (status != RET_OK) {
    MS_LOGE("OutTensor MallocData error: %d, nodeName: %s", status, this->name.c_str());
    return RET_ERROR;
  }
  status = this->Execute(inputs, outputs);
  if (status != RET_OK) {
    MS_LOGE("OpStack Execute failed: %d", status);
    return status;
  }
  return RET_OK;
}

OpBase *StackCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpStack(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpStack return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpStack InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpStack Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPUInferShape, OpT_Stack, StackCreate)

}  // namespace predict_c
}  // namespace mindspore