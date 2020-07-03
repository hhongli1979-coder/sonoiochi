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

#include "slice.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"

namespace mindspore {
namespace predict_c {
OpSlice::OpSlice(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc)
    : OpBaseSlice(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ops: OpSlice");
  auto param = opDef.attr_as_Slice();
  MS_ASSERT(param != nullptr);

  for (int i = 0; i < param->begin()->size(); i++) {
    begins.push_back(param->begin()->Get(i));
  }

  auto input_dims = inputs[0]->GetDims();
  for (int i = 0; i < param->size()->size(); i++) {
    auto src_size = param->size()->Get(i);
    auto real_size = src_size > 0 ? (src_size) : (input_dims[i] - begins[i]);
    sizes.push_back(real_size);
  }

  fmk_type_ = opDef.fmkType();
}

int OpSlice::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kSliceInputNum) {
    MS_LOGE("The number of input for slice must be %u, nodeName: %s", kSliceInputNum, name.c_str());
    return RET_ERROR;
  }
  if (outputs.size() != kSliceOutputNum) {
    MS_LOGE("The number of output for slice must be %u, nodeName: %s", kSliceOutputNum, name.c_str());
    return RET_ERROR;
  }

  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);
  auto inShape = inTensor->GetDims();
  size_t dimNumber = inShape.size();
  if (begins.size() != dimNumber || sizes.size() != dimNumber) {
    MS_LOGE("Attribute and input data have different dimNumber, node : %s", name.c_str());
    return RET_ERROR;
  }

  Vector<int64_t> outShape;
  for (size_t i = 0; i < sizes.size(); i++) {
    outShape.emplace_back(int64_t(sizes.at(i)));
  }
  outTensor->SetDataType(inTensor->GetDataType());
  outTensor->SetFormat(inTensor->GetFormat());
  outTensor->SetDims(outShape);
  return RET_OK;
}

int OpSlice::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kSliceInputNum);
  MS_ASSERT(outputs.size() == kSliceOutputNum);
  auto status = PreExecute(inputs, outputs, Format_NCHW);
  if (status != RET_OK) {
    MS_LOGE("PreExecute failed: %d", status);
    return status;
  }
  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);

  ends.clear();
  strides.clear();
  for (size_t i = 0; i < begins.size(); i++) {
    strides.emplace_back(1);
    ends.emplace_back(begins.at(i) + sizes.at(i));
  }
  switch (outTensor->GetDataType()) {
    case DataType_DT_UINT8: {
      status = DoSlice<uint8_t>(inTensor->GetData(), inTensor->GetDims(), outTensor);
    } break;
    case DataType_DT_INT32: {
      status = DoSlice<int32_t>(inTensor->GetData(), inTensor->GetDims(), outTensor);
    } break;
    case DataType_DT_FLOAT: {
      status = DoSlice<float>(inTensor->GetData(), inTensor->GetDims(), outTensor);
    } break;
    case DataType_DT_INT8: {
      status = DoSlice<int8_t>(inTensor->GetData(), inTensor->GetDims(), outTensor);
    } break;
    case DataType_DT_UINT32: {
      status = DoSlice<uint32_t>(inTensor->GetData(), inTensor->GetDims(), outTensor);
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
  status = PostExecute(inputs, outputs, Format_NCHW);
  if (status != RET_OK) {
    MS_LOGE("PostExecute failed: %d", status);
    return status;
  }
  return RET_OK;
}

OpBase *SliceCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpSlice(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpSlice return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSlice InferShape Failed");
    return nullptr;
  }

  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSlice Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Slice, SliceCreate)
}  // namespace predict_c
}  // namespace mindspore
