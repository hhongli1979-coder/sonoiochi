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

#include "strided_slice.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"

namespace mindspore {
namespace predict_c {
#define kStridedSliceInputNum 1

OpStridedSlice::OpStridedSlice(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpBaseSlice(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ops: OpStridedSlice");
  auto param = opDef.attr_as_StridedSlice();
  MS_ASSERT(param != nullptr);
  auto oriNewAxisMask = param->newAxisMask();
  auto oriBeginMask = param->beginMask();
  auto oriEndMask = param->endMask();
  auto oriEllipsisMask = param->ellipsisMask();
  auto oriShrinkAxisMask = param->shrinkAxisMask();
  for (size_t i = 0; i < param->begin()->size(); i++) {
    begins.push_back(param->begin()->Get(i));
  }
  for (size_t i = 0; i < param->end()->size(); i++) {
    ends.push_back(param->end()->Get(i));
  }
  for (size_t i = 0; i < param->stride()->size(); i++) {
    strides.push_back(param->stride()->Get(i));
  }
  this->oriInDimNum = begins.size();
  MS_ASSERT(oriInDimNum == ends.size());
  MS_ASSERT(oriInDimNum == strides.size());
  newAxisMask.resize(oriInDimNum);
  beginMask.resize(oriInDimNum);
  endMask.resize(oriInDimNum);
  ellipsisMask.resize(oriInDimNum);
  shrinkAxisMask.resize(oriInDimNum);
  for (size_t i = 0; i < newAxisMask.size(); i++) {
    newAxisMask.at(i) = uint32_t(oriNewAxisMask) & (1 << i);
  }
  for (size_t i = 0; i < beginMask.size(); i++) {
    beginMask.at(i) = uint32_t(oriBeginMask) & (1 << i);
  }
  for (size_t i = 0; i < endMask.size(); i++) {
    endMask.at(i) = uint32_t(oriEndMask) & (1 << i);
  }
  for (size_t i = 0; i < ellipsisMask.size(); i++) {
    ellipsisMask.at(i) = uint32_t(oriEllipsisMask) & (1 << i);
  }
  for (size_t i = 0; i < shrinkAxisMask.size(); i++) {
    shrinkAxisMask.at(i) = uint32_t(oriShrinkAxisMask) & (1 << i);
  }
}

void OpStridedSlice::ApplyNewAxisMask() {
  for (size_t i = 0; i < newAxisMask.size(); i++) {
    if (newAxisMask.at(i)) {
      inShape.insert(inShape.begin() + i, 1);
      begins.at(i) = 0;
      ends.at(i) = 1;
      strides.at(i) = 1;
      begins.emplace_back(0);
      ends.emplace_back(inShape.at(inShape.size() - 1));
      strides.emplace_back(1);
      beginMask.at(i) = false;
      endMask.at(i) = false;
      ellipsisMask.at(i) = false;
      shrinkAxisMask.at(i) = false;
    }
  }
}

void OpStridedSlice::ApplyBeginMask() {
  for (size_t i = 0; i < oriInDimNum; i++) {
    if (beginMask.at(i)) {
      begins.at(i) = 0;
    }
  }
}

void OpStridedSlice::ApplyEndMask() {
  for (size_t i = 0; i < oriInDimNum; i++) {
    if (endMask.at(i)) {
      ends.at(i) = inShape.at(i);
    }
  }
}

// only one bit will set
void OpStridedSlice::ApplyEllipsisMask() {
  for (size_t i = 0; i < oriInDimNum; i++) {
    if (ellipsisMask.at(i)) {
      begins.at(i) = 0;
      ends.at(i) = inShape.at(i);
      break;
    }
  }
}

void OpStridedSlice::ApplyShrinkAxisMask() {
  MS_ASSERT(shrinkAxisMask.size() == oriInDimNum);
  auto oldOutShape = outShape;
  outShape.clear();
  for (size_t i = 0; i < oriInDimNum; i++) {
    if (!shrinkAxisMask.at(i)) {
      outShape.emplace_back(oldOutShape.at(i));
    } else {
      ends.at(i) = begins.at(i) + 1;
      strides.at(i) = 1;
    }
  }
  for (size_t i = oriInDimNum; i < oldOutShape.size(); i++) {
    outShape.emplace_back(oldOutShape.at(i));
  }
}

// 1. apply newAxisMask to inShape begin end stride beginMask endMask ellipsisMask
// 2. apply beginMask and endMask to begins and ends (need check newAxisMask)
// 3. apply ellipsisMask to begins and ends (need check newAxisMask)
// 4. cal outShape
// 5. apply shrinkAxisMask to outShape
int OpStridedSlice::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kStridedSliceInputNum) {
    MS_LOGE("The number of input for stride_slice must be %u, nodeName: %s", kStridedSliceInputNum, name.c_str());
    return RET_ERROR;
  }
  if (outputs.size() != kStridedSliceOutputNum) {
    MS_LOGE("The number of output for stride_slice must be %u, nodeName: %s", kStridedSliceOutputNum, name.c_str());
    return RET_ERROR;
  }
  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);
  inShape = inTensor->GetDims();
  MS_ASSERT(inShape.size() == oriInDimNum);
  MS_ASSERT(begins.size() == oriInDimNum);
  MS_ASSERT(ends.size() == oriInDimNum);
  MS_ASSERT(strides.size() == oriInDimNum);

  ApplyNewAxisMask();
  ApplyBeginMask();
  ApplyEndMask();
  ApplyEllipsisMask();

  outShape.clear();
  outShape.resize(inShape.size());
  for (size_t i = 0; i < inShape.size(); i++) {
    if (i < oriInDimNum && newAxisMask.at(i)) {
      outShape.at(i) = 1;
    } else {
      outShape.at(i) = (ends.at(i) - begins.at(i)) / strides.at(i);
    }
  }

  outShapeBeforeShrink = outShape;
  ApplyShrinkAxisMask();

  outputs.front()->SetDims(outShape);
  outputs.front()->SetFormat(inputs.front()->GetFormat());
  outputs.front()->SetDataType(inputs.front()->GetDataType());
  // todo(00500767) do Special for openclose
  auto status = outputs.front()->MallocData();
  if (status != RET_OK) {
    MS_LOGE("OutTensor MallocData error: %d, nodeName: %s", status, this->name.c_str());
    return RET_ERROR;
  }
  if (inTensor->GetData() != nullptr) {
    status = this->Execute(inputs, outputs);
    if (status != RET_OK) {
      MS_LOGE("OpStridedSlice Execute failed: %d", status);
      return status;
    }
    MS_ASSERT(outTensor->GetData() != nullptr);
  }
  return RET_OK;
}

int OpStridedSlice::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kStridedSliceInputNum);
  MS_ASSERT(outputs.size() == kStridedSliceOutputNum);
  auto status = PreExecute(inputs, outputs, Format_NCHW);
  if (status != RET_OK) {
    MS_LOGE("PreExecute failed: %d", status);
    return status;
  }
  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);

  outTensor->SetDims(outShapeBeforeShrink);
  switch (outTensor->GetDataType()) {
    case DataType_DT_UINT8: {
      status = DoSlice<uint8_t>(inTensor->GetData(), inShape, outTensor);
    } break;
    case DataType_DT_INT32: {
      status = DoSlice<int32_t>(inTensor->GetData(), inShape, outTensor);
    } break;
    case DataType_DT_FLOAT: {
      status = DoSlice<float>(inTensor->GetData(), inShape, outTensor);
    } break;
    case DataType_DT_INT8: {
      status = DoSlice<int8_t>(inTensor->GetData(), inShape, outTensor);
    } break;
    case DataType_DT_UINT32: {
      status = DoSlice<uint32_t>(inTensor->GetData(), inShape, outTensor);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", outTensor->GetDataType());
      return RET_ERROR;
    }
  }
  if (status != RET_OK) {
    MS_LOGE("DoSlice error: %d", status);
    return status;
  }

  outTensor->SetDims(outShape);
  status = PostExecute(inputs, outputs, Format_NCHW);
  if (status != RET_OK) {
    MS_LOGE("PostExecute failed: %d", status);
    return status;
  }
  return RET_OK;
}

OpBase *StridedSliceCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpStridedSlice(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpStridedSlice return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpStridedSlice InferShape Failed");
    return nullptr;
  }

  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpStridedSlice Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_StridedSlice, StridedSliceCreate)
}  // namespace predict_c
}  // namespace mindspore
