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

#include "reverse.h"
#include "csrc/op_registry.h"
#include "common_c/utils.h"

namespace mindspore {
namespace predict_c {
OpReverse::OpReverse(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpReverse");
  auto reverseParam = opDef.attr_as_Reverse();
  MS_ASSERT(reverseParam != nullptr);

  auto axisVector = reverseParam->axis();
  for (auto iter = axisVector->begin(); iter != axisVector->end(); iter++) {
    axis.emplace_back(*iter);
  }
}

int OpReverse::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kReverseInputNum) {
    MS_LOGE("OpReverse should has %d inputs, actual : %zu", kReverseInputNum, inputs.size());
    return RET_ERROR;
  }
  auto &inTensor = inputs.at(0);
  MS_ASSERT(inTensor != nullptr);
  auto &outTensor = outputs.at(0);
  MS_ASSERT(outTensor != nullptr);

  outTensor->SetDataType(inTensor->GetDataType());
  outTensor->SetFormat(inTensor->GetFormat());
  outTensor->SetDims(inTensor->GetDims());

  return RET_OK;
}

template <typename T>
int OpReverse::ReversePerAxis(const Tensor *output, int axis) {
  auto dims = output->GetDims();
  size_t area = output->Stride(axis);
  size_t innerCount = dims[axis];
  size_t outerCount = 1;
  for (int i = 0; i < axis; ++i) {
    outerCount *= output->GetDims()[i];
  }
  auto dataPtr = static_cast<T *>(output->GetData());

  T *tmp = (T *)malloc(area * sizeof(T *));
  (void)memset(tmp, 0, area * sizeof(T *));
  for (size_t outer = 0; outer < outerCount; outer++) {
    for (size_t inner = 0; inner < innerCount / 2; inner++) {
      int leftOffest = outer * innerCount * area + inner * area;
      (void)memcpy(tmp, dataPtr + leftOffest, area * sizeof(T));

      int rightOffest = outer * innerCount * area + area * (innerCount - 1 - inner);
      (void)memcpy(dataPtr + leftOffest, dataPtr + rightOffest, area * sizeof(T));

      (void)memcpy(dataPtr + rightOffest, tmp, area * sizeof(T));
    }
  }
  return RET_OK;
}

template <typename T>
int OpReverse::ReverseRun(const Tensor *input, const Tensor *output) {
  (void)memcpy(output->GetData(), input->GetData(), input->GetElementSize() * sizeof(T));

  for (size_t i = 0; i < axis.size(); i++) {
    ReversePerAxis<T>(output, axis[i]);
  }
  return RET_OK;
}

int OpReverse::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  // number of reverse dims can not be greater than input dims
  MS_ASSERT(axis.size() <= inputs[0]->GetNDim());
  auto curFormat = inputs[0]->GetFormat();

  // Only support Nhwc format for tensorflow
  auto ret = PreExecute(inputs, outputs, Format_NHWC);
  if (ret != RET_OK) {
    MS_LOGE("OpReverse PreExecute failed.");
  }
  auto input = inputs[0];
  auto output = outputs[0];

  switch (input->GetDataType()) {
    case DataType_DT_UINT8: {
      ReverseRun<uint8_t>(input, output);
    } break;
    case DataType_DT_INT32: {
      ReverseRun<int32_t>(input, output);
    } break;
    case DataType_DT_FLOAT: {
      ReverseRun<float>(input, output);
    } break;
    case DataType_DT_INT8: {
      ReverseRun<int8_t>(input, output);
    } break;
    case DataType_DT_UINT32: {
      ReverseRun<uint32_t>(input, output);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", input->GetDataType());
      return RET_ERROR;
    }
  }

  ret = PostExecute(inputs, outputs, curFormat);
  if (ret != RET_OK) {
    MS_LOGE("OpReverse PostExecute failed.");
  }
  return RET_OK;
}

OpBase *ReverseCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpReverse> op(new (std::nothrow) OpReverse(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new OpReverse return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpReverse InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpReverse Init Failed");
    return nullptr;
  }
  return op.release();
}

REG_OP(kCPU, OpT_Reverse, ReverseCreate)
}  // namespace predict_c
}  // namespace mindspore
