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

#include "concat_fp32.h"
#include "common/op_func_comm.h"

using namespace std;
namespace mindspore {
namespace predict_c {
ConcatFp32::ConcatFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                       const InnerContext *ctx, const OpDesc &desc)
    : OpConcat(inputs, outputs, opDef, ctx, desc) {}

int ConcatFp32::concatBatch(const Vector<Tensor *> inputs, Tensor *output) {
  auto outputPtr = (float *)output->GetData();
  for (size_t inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
    auto input = inputs[inputIndex];
    auto inputPtr = (float *)input->GetData();
    (void)memcpy(outputPtr, inputPtr, input->GetElementSize() * sizeof(float));
    outputPtr += input->GetElementSize();
  }

  return RET_OK;
}

int ConcatFp32::concatChannel(const Vector<Tensor *> inputs, Tensor *output) {
  auto outputPtr = (float *)output->GetData();
  auto outputSize = output->Width() * output->Height();

  bool NchwFormatTran = false;
  int tmpChannel = 0;
  for (int i = 0; i < inputs.size(); i++) {
    if (inputs[i]->Channel() % 4 != 0) {
      NchwFormatTran = true;
    }
    tmpChannel += ROUND_UP(inputs[i]->Channel(), 4);
  }
  int64_t tmpDims[] = {1, tmpChannel, output->Height(), output->Width()};

  if (NchwFormatTran) {
    Unique_ptr<Tensor> tmpOutput(new Tensor(DataType_DT_FLOAT, Vector<int64_t >(tmpDims, 4), Format_NCHW, nullptr));
    tmpOutput->MallocData();
    auto tmpOutPtr = (float *)tmpOutput->GetData();
    for (int batchIndex = 0; batchIndex < output->Batch(); batchIndex++) {
      auto curTmpPtr = tmpOutPtr;
      for (int inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
        auto input = inputs[inputIndex];

        int size = input->Width() * input->Height() * input->Channel();
        MSUnpackC4(curTmpPtr, (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch(),
                   input->Width() * input->Height(), input->Channel());
        curTmpPtr += size;
      }
      MSPackC4((float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch(), tmpOutPtr,
               output->Width() * output->Height(), output->Channel());
    }
    return RET_OK;
  }

  for (int batchIndex = 0; batchIndex < output->Batch(); batchIndex++) {
    int curCIndex = 0;
    for (size_t inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
      auto input = inputs[inputIndex];
      int icc4 = UP_DIV(input->Channel(), 4) * 4;
      auto inputPtr = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
      auto dstPtr = outputPtr + outputSize * curCIndex + batchIndex * output->GetElementSize() / output->Batch();
      (void)memcpy(dstPtr, inputPtr, outputSize * icc4 * sizeof(float));
      curCIndex += icc4;
    }
  }
  return RET_OK;
}

int ConcatFp32::concatHeight(const Vector<Tensor *> inputs, Tensor *output) {
  const int occ4 = UP_DIV(output->Channel(), 4);
  const int height = output->Height();
  const int width = output->Width();
  const int outputPlaneStride = 4 * height * width;
  const int outputLineStride = 4 * width;

  for (int batchIndex = 0; batchIndex < output->Batch(); ++batchIndex) {
    auto outputPtr = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    int currentPositionH = 0;
    for (size_t inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
      auto input = inputs[inputIndex];
      auto inputPtr = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
      int inputH = input->Height();
      int inputPlaneStride = input->Width() * input->Height() * 4;
      for (int z = 0; z < occ4; ++z) {
        float *dstZ = outputPtr + outputPlaneStride * z;
        float *srcZ = inputPtr + inputPlaneStride * z;
        (void)memcpy(dstZ + currentPositionH * outputLineStride,  srcZ,
                        inputPlaneStride * sizeof(float));
      }
      currentPositionH += inputH;
    }
  }
  return RET_OK;
}

int ConcatFp32::concatWidth(const Vector<Tensor *> inputs, Tensor *output) {
  const int occ4 = UP_DIV(output->Channel(), 4);
  const int height = output->Height();
  const int width = output->Width();
  const int outputPlaneStride = 4 * height * width;
  const int outputLineStride = 4 * width;

  for (int batchIndex = 0; batchIndex < output->Batch(); ++batchIndex) {
    int currentPositionW = 0;
    auto outputPtr = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();

    for (size_t inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
      auto input = inputs[inputIndex];
      auto inputPtr = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
      int inputPlaneStride = input->Height() * input->Width() * 4;
      int inputW = input->Width();
      int inputLineStride = inputW * 4;
      for (int z = 0; z < occ4; ++z) {
        float *dstZ = outputPtr + outputPlaneStride * z;
        float *srcZ = inputPtr + inputPlaneStride * z;
        for (int y = 0; y < height; ++y) {
          float *dstY = dstZ + outputLineStride * y + currentPositionW * 4;
          float *srcY = srcZ + inputLineStride * y;
          (void)memcpy(dstY, srcY, 4 * inputW * sizeof(float));
        }
      }
      currentPositionW += inputW;
    }
  }
  return RET_OK;
}

int ConcatFp32::commonConcat(const Vector<Tensor *> inputs, Tensor *output) {
  auto outputDims = output->GetDims();
  int outsideSize = 1;
  for (int i = 0; i < real_axis_; ++i) {
    outsideSize *= outputDims[i];
  }
  int insideStride = 4;
  for (int i = real_axis_ + 1; i < output->GetNDim(); i++) {
    insideStride *= outputDims[i];
  }
  int outsideStride = insideStride * outputDims[real_axis_];

  int sumAxis = 0;
  auto outputPtr = (uint8_t *)output->GetData();
  for (size_t inptIndex = 0; inptIndex < inputs.size(); inptIndex++) {
    auto input = inputs[inptIndex];
    if (0 == input->GetNDim()) {
      continue;
    }
    auto inputPtr = (uint8_t *)input->GetData();
    int inputPlaneStride = input->GetDims()[real_axis_] * insideStride;

    for (int z = 0; z < outsideSize; ++z) {
      auto dstZ = outputPtr + outsideStride * z + sumAxis * insideStride;
      auto srcZ = inputPtr + inputPlaneStride * z;

      (void)memcpy(dstZ, srcZ, inputPlaneStride);
    }
    sumAxis += input->GetDims()[real_axis_];
  }

  return RET_OK;
}

int ConcatFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto curFormat = inputs[0]->GetFormat();
  PreExecute(inputs, outputs, curFormat);

  if (curFormat == Format_NC4HW4) {
    switch (real_axis_) {
      case 0:
        concatBatch(inputs, outputs[0]);
        break;
      case 1:
        concatChannel(inputs, outputs[0]);
        break;
      case 2:
        concatHeight(inputs, outputs[0]);
        break;
      case 3:
        concatWidth(inputs, outputs[0]);
        break;
      default:
        break;
    }
  } else {
    // common concat
    commonConcat(inputs, outputs[0]);
  }

  PostExecute(inputs, outputs, curFormat);
  return RET_OK;
}

int ConcatFp32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return OpConcat::Init(inputs, outputs);
}

int ConcatFp32::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return OpConcat::InferShape(inputs, outputs);
}
}  // namespace predict_c
}  // namespace mindspore
