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

#include "split_fp32.h"

using namespace std;
namespace mindspore {
namespace predict_c {
int SplitFp32::tfSplit(Tensor *input, const Vector<Tensor *> outputs) {
  auto inputPtr = (float *)input->GetData();
  auto inputDims = input->GetDims();

  int out_count = 1;
  for (int i = 0; i < splitDim; i++) {
    out_count *= inputDims[i];
  }
  int in_stride = 1;
  for (int i = splitDim + 1; i < input->GetNDim(); i++) {
    in_stride *= inputDims[i];
  }
  int out_stride = in_stride * inputDims[splitDim];

  int sumAxis = 0;
  for (size_t outputIndex = 0; outputIndex < outputs.size(); outputIndex++) {
    auto output = outputs[outputIndex];
    auto outputPtr = (float *)output->GetData();
    int outputPlanStride = output->GetDims()[splitDim] * in_stride;

    for (int z = 0; z < out_count; z++) {
      auto dstPtr = outputPtr + outputPlanStride * z;
      auto srcPtr = inputPtr + out_stride * z + sumAxis * in_stride;

      (void)memcpy(dstPtr, srcPtr, outputPlanStride * sizeof(float));
    }
    sumAxis += output->GetDims()[splitDim];
  }

  return RET_OK;
}

int SplitFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto status = PreExecute(inputs, outputs, Format_NCHW);
  if (status != RET_OK) {
    MS_LOGE("PreExecute failed: %d", status);
    return status;
  }

  tfSplit(inputs[0], outputs);

  status = PostExecute(inputs, outputs, Format_NCHW);
  if (status != RET_OK) {
    MS_LOGE("PostExecute failed: %d", status);
    return status;
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
