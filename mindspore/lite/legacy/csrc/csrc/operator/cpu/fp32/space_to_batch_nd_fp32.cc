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

#include <src/op_common.h>
#include <src/operator/cpu/common/op_func_comm.h>
#include "space_to_batch_nd_fp32.h"

using namespace std;
namespace mindspore {
namespace predict_c {
int SpaceToBatchNdFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto input = inputs[0];
  auto output = outputs[0];

  const int64_t channelsDiv4 = UP_DIV(input->Channel(), 4);
  const int64_t inHeight = input->Height();
  const int64_t inWidth = input->Width();
  const int64_t inBatch = input->Batch();
  const int64_t outHeight = output->Height();
  const int64_t outWidth = output->Width();
  const int64_t outBatch = output->Batch();
  const int64_t inPlaneC4 = inHeight * inWidth * 4;
  const int64_t outPlaneC4 = outHeight * outWidth * 4;
  const auto inputDataBase = (float *)input->GetData();
  auto outDataBase = (float *)output->GetData();
  memset(outDataBase, 0, output->GetDataSize());

  const int64_t blockShapeWidth = blockShape[0];
  const int64_t blockShapeHeight = blockShape[1];
  const int64_t padTop = paddings[0];
  const int64_t padLeft = paddings[1];

  for (int ob = 0; ob < outBatch; ob++) {
    int64_t ib = ob % inBatch;
    int64_t strideW = (ob / inBatch) % blockShapeWidth;
    int64_t strideH = (ob / inBatch) / blockShapeWidth;

    auto inDataBatch = inputDataBase + ib * channelsDiv4 * inPlaneC4;
    auto outDataBatch = outDataBase + ob * channelsDiv4 * outPlaneC4;

    const int64_t validHStart = MSMAX(0, (padTop - strideH + blockShapeHeight - 1) / blockShapeHeight);
    const int64_t validHEnd = MSMIN(outHeight, (inHeight + padTop - strideH + blockShapeHeight - 1) / blockShapeHeight);
    const int64_t validWStart = MSMAX(0, (padLeft - strideW + blockShapeWidth - 1) / blockShapeWidth);
    const int64_t validWEnd = MSMIN(outWidth, (inWidth + padLeft - strideW + blockShapeWidth - 1) / blockShapeWidth);

    for (int c = 0; c < channelsDiv4; ++c) {
      auto inDataChannel = inDataBatch + c * inPlaneC4;
      auto outDataChannel = outDataBatch + c * outPlaneC4;

      for (int64_t outH = validHStart; outH < validHEnd; ++outH) {
        auto outDataHeight = outDataChannel + outH * outWidth * 4;
        int64_t inHeightIndex = outH * blockShapeHeight + strideH - padTop;
        int64_t inWidthIndex = validWStart * blockShapeWidth + strideW - padLeft;
        auto inDataValid = inDataChannel + (inHeightIndex * inWidth + inWidthIndex) * 4;
        MSCopyC4WithStride(inDataValid, outDataHeight + validWStart * 4, blockShapeWidth * 4, 4,
                           validWEnd - validWStart);
      }
    }
  }

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore