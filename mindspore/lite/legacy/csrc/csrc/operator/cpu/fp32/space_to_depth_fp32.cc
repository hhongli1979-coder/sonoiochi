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

#include "space_to_depth_fp32.h"
#include <src/op_common.h>
#include <src/operator/cpu/common/op_func_comm.h>

using namespace std;
namespace mindspore {
namespace predict_c {
int SpaceToDepthFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto input = inputs[0];
  auto output = outputs[0];

  const int64_t inputBatch = input->Batch();
  const int64_t inputHeight = input->Height();
  const int64_t inputWidth = input->Width();
  const int64_t inputChannels = input->Channel();

  const int64_t outputHeight = output->Height();
  const int64_t outputWidth = output->Width();
  const int64_t outputChannels = output->Channel();

  auto inputOrigin = (float *)input->GetData();
  auto outputDest = (float *)output->GetData();

  // NHWC
  for (int b = 0; b < inputBatch; b++) {
    for (int h = 0; h < inputHeight; h++) {
      const int oh = h / blockSize;
      const int offsetH = h % blockSize;
      for (int w = 0; w < inputWidth; w++) {
        const int ow = w / blockSize;
        const int offsetW = w % blockSize;
        const int64_t offsetC = (offsetH * blockSize + offsetW) * inputChannels;
        for (int c = 0; c < inputChannels; c++) {
          const int64_t oc = c + offsetC;
          const int64_t offsetO = b * outputHeight * outputWidth * outputChannels + oh * outputWidth * outputChannels +
                                  ow * outputChannels + oc;
          const int64_t offsetI =
            b * inputHeight * inputWidth * inputChannels + h * inputWidth * inputChannels + w * inputChannels + c;
          outputDest[offsetO] = inputOrigin[offsetI];
        }
      }
    }
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore