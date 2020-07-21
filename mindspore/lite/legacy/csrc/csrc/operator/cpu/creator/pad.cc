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

#include "pad.h"

namespace mindspore {
namespace predict_c {
OpPad::OpPad(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
             const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpPadFloat32");
  auto param = opDef.attr_as_Pad();
  MS_ASSERT(param != nullptr);
  for (auto pad : *(param->paddings())) {
    paddings.push_back(pad);
  }
  paddingMode = param->paddingmode();
}

int OpPad::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpPad::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                   const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto status = PreExecute(inputs, outputs, Format_NCHW);
  if (status != RET_OK) {
    MS_LOGE("PreExecute failed: %d", status);
    return status;
  }
  auto input = inputs[0];
  auto output = outputs[0];
  MS_ASSERT(input->GetDataType() == DataType_DT_FLOAT);
  MS_ASSERT(output->GetDataType() == DataType_DT_FLOAT);
  auto outputData = static_cast<float *>(output->GetData());
  auto inputData = static_cast<float *>(input->GetData());
  if (output->GetFormat() == Format_NC4HW4) {
    output->SetFormat(Format_NCHW);
    (void)memset(outputData, 0, output->GetDataSize());
    output->SetFormat(Format_NC4HW4);
  } else {
    (void)memset(outputData, 0, output->GetDataSize());
  }

  MS_ASSERT(output->GetNDim() == 4);
  auto inDim0 = input->GetDims()[0];
  auto inDim1 = input->GetDims()[1];
  auto inDim2 = input->GetDims()[2];
  auto inDim3 = input->GetDims()[3];
  auto inStride0 = inDim1 * inDim2 * inDim3;
  auto inStride1 = inDim2 * inDim3;
  auto inStride2 = inDim3;
  auto outDim1 = output->GetDims()[1];
  auto outDim2 = output->GetDims()[2];
  auto outDim3 = output->GetDims()[3];
  auto outStride0 = outDim1 * outDim2 * outDim3;
  auto outStride1 = outDim2 * outDim3;
  auto outStride2 = outDim3;
  for (size_t d0 = 0; d0 < inDim0; d0++) {
    for (size_t d1 = 0; d1 < inDim1; d1++) {
      for (size_t d2 = 0; d2 < inDim2; d2++) {
        for (size_t d3 = 0; d3 < inDim3; d3++) {
          size_t outOffset = (d0 + paddings[0]) * outStride0 + (d1 + paddings[2]) * outStride1 +
                             (d2 + paddings[4]) * outStride2 + (d3 + paddings[6]);
          outputData[outOffset] = inputData[d0 * inStride0 + d1 * inStride1 + d2 * inStride2 + d3];
        }
      }
    }
  }
  status = PostExecute(inputs, outputs, Format_NCHW);
  if (status != RET_OK) {
    MS_LOGE("PostExecute failed: %d", status);
    return status;
  }
  return RET_OK;
}

int OpPad::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                      const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto xShape = inputs[0]->GetDims();
  Vector<int64_t> outputShape(xShape);
  for (int i = 0; i < xShape.size(); i++) {
    outputShape[i] += (paddings[2 * i] + paddings[2 * i + 1]);
  }
  outputs[0]->SetDims(outputShape);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  outputs[0]->SetDataType(inputs[0]->GetDataType());
  return RET_OK;
}

OpBase *PadCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                  const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpPad(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpPad return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpPad InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpPad Init Failed");
    return nullptr;
  }
  return op;
}

// REG_OP(kCPUInferShape, OpT_Pad, PadCreate)
REG_OP(kCPU, OpT_Pad, PadCreate)

}  // namespace predict_c
}  // namespace mindspore
