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

#include "caffe_crop_fp32.h"
#include "csrc/runtime/runtime_api.h"

using namespace std;
namespace mindspore {
namespace predict_c {
int CropRun(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  auto caffeCrop = (CaffeCropFp32*)cdata;
  caffeCrop->cropCopy(task_id);
  return RET_OK;
}

void CaffeCropFp32::cropCopy(int tId) {
  const int outImgSize = outTensor->GetElementSize() / outTensor->Batch();
  const int outHW = outTensor->Stride(1) * 4;
  const int inImgSize = inTensor->GetElementSize() / inTensor->Batch();
  const int inHW = inTensor->Stride(1) * 4;

  const float* inData = (float*)inTensor->GetData();
  float* outData = (float*)outTensor->GetData();

  const int outChannels = UP_DIV(outTensor->Channel(), 4);
  const int tIdStride = UP_DIV(outChannels, threadCount);
  const int outWidth = outTensor->Width() * 4;
  const int inWidth = inTensor->Width() * 4;

  for (int b = 0; b < inTensor->Batch(); b++) {
    for (int t = 0; t < tIdStride; t++) {
      auto c = t + tId * tIdStride;
      if (c >= outChannels) {
          return;
      }
      for (int h = 0; h < outTensor->Height(); h++) {
        float* outPtr = outData + b * outImgSize + c * outHW + h * outWidth;
        const float* inPtr = inData + (b + inOffset[0]) * inImgSize + (c + inOffset[1]) * inHW +
                             (h + inOffset[2]) * inWidth + inOffset[3] * 4;
        (void)memcpy(outPtr, inPtr, sizeof(float) * outWidth);
      }
    }
  }
  return;
}

int CaffeCropFp32::Execute(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  PreExecute(inputs, outputs);

  inTensor = inputs[0];
  outTensor = outputs[0];
  auto inputDim = inTensor->GetNDim();
  inOffset.resize(inputDim);

  for (int i = 0; i < inputDim; ++i) {
    int cropOffset = 0;
    if (i >= axis) {
      if (offsets.size() == 1) {
        cropOffset = offsets[0];
      } else if (offsets.size() > 1) {
        cropOffset = offsets[i - axis];
      }
    }
    inOffset[i] = cropOffset;
  }

  auto ret = LiteBackendParallelLaunch(CropRun, this, threadCount);
  if (ret != RET_OK) {
    return ret;
  }

  PostExecute(inputs, outputs);
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
