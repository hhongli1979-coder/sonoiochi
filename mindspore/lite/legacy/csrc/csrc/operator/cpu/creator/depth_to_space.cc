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

#include "depth_to_space.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpDepthToSpace::OpDepthToSpace(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpDepthToSpace");
  auto param = opDef.attr_as_DepthToSpace();
  MS_ASSERT(param != nullptr);
  blockSize = param->blockSize();
  MS_ASSERT(blockSize > 0);
}

int OpDepthToSpace::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                               const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  format = inputs[0]->GetFormat();
  auto xShape = inputs[0]->GetDims();
  MS_ASSERT(xShape.size() == 4);
  Vector<int64_t> outputShape(4);
  if (format == Format_NCHW) {
    MS_ASSERT(xShape[1] >= (blockSize * blockSize) && xShape[1] % (blockSize * blockSize) == 0);
    outputShape = {xShape[0], xShape[1] / (blockSize * blockSize), xShape[2] * blockSize, xShape[3] * blockSize};
  } else if (format == Format_NHWC) {
    MS_ASSERT(xShape[3] >= (blockSize * blockSize) && xShape[3] % (blockSize * blockSize) == 0);
    outputShape = {xShape[0], xShape[1] * blockSize, xShape[2] * blockSize, xShape[3] / (blockSize * blockSize)};
  } else {
    MS_LOGE("Format %s is not supported by op spaceToDepth", EnumNameFormat(format));
    return RET_ERROR;
  }
  auto dataType = inputs.at(0)->GetDataType();
  outputs[0]->SetDims(outputShape);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  outputs[0]->SetDataType(dataType);
  return RET_OK;
}

int OpDepthToSpace::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                            const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto inputTensor = inputs.at(0);
  auto outputTensor = outputs.at(0);
  auto inputDims = inputs.at(0)->GetDims();
  auto outputDims = outputs.at(0)->GetDims();
  auto outC = outputTensor->Channel();
  auto outW = outputTensor->Width();
  auto outH = outputTensor->Height();

  auto inC = inputTensor->Channel();
  auto inW = inputTensor->Width();
  auto inH = inputTensor->Height();
  auto inN = inputTensor->Batch();

  auto inputPtr = static_cast<float *>(inputTensor->GetData());
  auto outputPtr = static_cast<float *>(outputTensor->GetData());

  auto size1 = outC * outH * outW;
  int outoffset = blockSize * outW * outC;
  int inputLoop = inH * inW;

  if (format == Format_NHWC) {
    for (int n = 0; n < inN; n++) {
      auto outOffset1 = n * size1;
      auto inputOffset1 = outOffset1;
      for (int l = 0; l < inH; l++) {
        auto outOffset2 = outOffset1 + l * outoffset;
        auto inputOffset2 = inputOffset1 + l * inC * inW;
        for (int w = 0; w < inW; w++) {
            auto inputOffset3 = inputOffset2 + w * inC;
            auto outOffset3 = outOffset2 + w * blockSize * outC;
            for (int b = 0; b < blockSize; b++ ){
                auto outData = outputPtr + outOffset3 + b * outW * outC;
                auto inData = inputPtr + inputOffset3 + b * blockSize * outC;
                (void)memcpy(outData, inData, blockSize * outC * sizeof(float));
            }
        }
      }
    }
  } else {
    MS_LOGE("Not support this format %d", format);
  }
  return RET_OK;
}

OpBase *DepthToSpaceCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpDepthToSpace(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpDepthToSpace return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpDepthToSpace InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpDepthToSpace Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_DepthToSpace, DepthToSpaceCreate)
}  // namespace predict_c
}  // namespace mindspore