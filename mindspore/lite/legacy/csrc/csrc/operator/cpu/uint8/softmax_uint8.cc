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

#include "softmax_uint8.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "csrc/operator/cpu/common/fixed_point.h"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace mindspore {
namespace predict_c {
SoftmaxUint8::SoftmaxUint8(const Vector<mindspore::predict_c::Tensor *> &inputs,
                           const Vector<mindspore::predict_c::Tensor *> &outputs,
                           const mindspore::predict_c::OpDef &opDef, const mindspore::predict_c::InnerContext *ctx,
                           const mindspore::predict_c::OpDesc &desc)
    : OpSoftmax(inputs, outputs, opDef, ctx, desc) {}

const int kScaledDiffIntegerBits = 5;
const int kAccumulationIntegerBits = 12;

int SoftmaxUint8::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == 2);
  MS_ASSERT(quantArgs.at(0) != nullptr);
  inputScale = quantArgs.at(0)->scale;

  // todo
  beta = 1;
  float scale = inputScale;
  PreprocessSoftmaxScaling(beta, scale, kScaledDiffIntegerBits, &inputMultiplier, &inputLeftShift);
  diffMin = -1.0 * CalculateInputRadius(kScaledDiffIntegerBits, inputLeftShift);

  Tensor *input = inputs[0];
  Tensor *output = outputs[0];

  MS_ASSERT(2 == input->GetNDim() || 4 == input->GetNDim());

  inputDims.clear();
  outputDims.clear();

  auto inDims = input->GetDims();
  auto outDims = output->GetDims();
  if (4 == input->GetNDim()) {
    for (int i = 0; i < input->GetNDim(); i++) {
      inputDims.push_back(inDims[i]);
    }
    for (int i = 0; i < output->GetNDim(); i++) {
      outputDims.push_back(outDims[i]);
    }
  } else {
    inputDims.push_back(inDims[0]);
    inputDims.push_back(1);
    inputDims.push_back(1);
    inputDims.push_back(inDims[1]);

    outputDims.push_back(inDims[0]);
    outputDims.push_back(1);
    outputDims.push_back(1);
    outputDims.push_back(inDims[1]);
  }

  return RET_OK;
}

void SoftmaxUint8::QuantizedSoftmax(const uint8_t *inputData, const Vector<int> &inputDims,
                                    int32_t inputBetaMultiplier, int32_t inputBetaLeftShift, uint8_t *output_data,
                                    const Vector<int> &outputDims) {
  using FixedPointScaledDiff = FixedPoint<int, kScaledDiffIntegerBits>;
  using FixedPointAccum = FixedPoint<int, kAccumulationIntegerBits>;
  using FixedPoint0 = FixedPoint<int, 0>;

  const int outerSize = inputDims.at(0) * inputDims.at(1) * inputDims.at(2);
  const int depth = inputDims.at(3);

  for (int b = 0; b < outerSize; ++b) {
    const uint8_t *inputDataPtr = inputData + b * depth;
    uint8_t *outputDataPtr = output_data + b * depth;

    // Determine the largest entry in the current row
    uint8_t maxInRow = 0;
    {
      int c = 0;
      for (; c < depth; ++c) {
        maxInRow = std::max(maxInRow, inputDataPtr[c]);
      }
    }

    FixedPointAccum sumOfExps = FixedPointAccum::Zero();
    {
      int c = 0;
      for (; c < depth; ++c) {
        int32_t inputDiff = static_cast<int32_t>(inputDataPtr[c]) - maxInRow;
        if (inputDiff >= diffMin) {
          const int32_t inputDiffRescaled =
            MultiplyByQuantizedMultiplierGreaterThanOne(inputDiff, inputBetaMultiplier, inputBetaLeftShift);
          const FixedPointScaledDiff scaledDiffF8 = FixedPointScaledDiff::FromRaw(inputDiffRescaled);
          sumOfExps = sumOfExps + Rescale<kAccumulationIntegerBits>(exp_on_negative_values(scaledDiffF8));
        }
      }
    }

    int fixedSumOfExps = sumOfExps.raw();
#if defined(_MSC_VER)
    int headroomPlusOne;
    {
      unsigned long leading_zero = 0;
      if (_BitScanReverse(&leading_zero, static_cast<uint32_t>(fixedSumOfExps))) {
        headroomPlusOne = 31 - leading_zero;
      } else {
        headroomPlusOne = 32;
      }
    }
#else
    int headroomPlusOne = __builtin_clz(static_cast<uint32_t>(fixedSumOfExps));
#endif

    int numBitsOverUnit = kAccumulationIntegerBits - headroomPlusOne;
    int32_t shiftedSumMinusOne = static_cast<int32_t>((static_cast<uint32_t>(fixedSumOfExps) << headroomPlusOne) -
                                                      (static_cast<uint32_t>(1) << 31));
    FixedPoint0 shiftedScale = one_over_one_plus_x_for_x_in_0_1(FixedPoint0::FromRaw(shiftedSumMinusOne));

    {
      int c = 0;
      for (; c < depth; ++c) {
        int32_t inputDiff = static_cast<int32_t>(inputDataPtr[c]) - maxInRow;
        if (inputDiff >= diffMin) {
          const int inputDiffRescaled =
            MultiplyByQuantizedMultiplierGreaterThanOne(inputDiff, inputBetaMultiplier, inputBetaLeftShift);
          const FixedPointScaledDiff scaledDiffF8 = FixedPointScaledDiff::FromRaw(inputDiffRescaled);
          FixedPoint0 expIn0 = exp_on_negative_values(scaledDiffF8);
          int unsatOutput = RoundingDivideByPOT((shiftedScale * expIn0).raw(), numBitsOverUnit + 31 - 8);
          outputDataPtr[c] = std::max(std::min(unsatOutput, 255), 0);
        } else {
          outputDataPtr[c] = 0;
        }
      }
    }
  }
}

int SoftmaxUint8::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs) {
  Tensor *input = inputs[0];
  Tensor *output = outputs[0];
  uint8_t *inputData = static_cast<uint8_t *>(input->GetData());
  uint8_t *outputData = static_cast<uint8_t *>(output->GetData());

  QuantizedSoftmax(inputData, inputDims, inputMultiplier, inputLeftShift, outputData, outputDims);

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
