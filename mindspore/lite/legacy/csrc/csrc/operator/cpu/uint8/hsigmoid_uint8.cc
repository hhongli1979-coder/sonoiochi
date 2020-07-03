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

#include "hsigmoid_uint8.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "csrc/operator/cpu/common/fixed_point.h"

namespace mindspore {
namespace predict_c {
HsigmoidUint8::HsigmoidUint8(const Vector<mindspore::predict_c::Tensor *> &inputs,
                             const Vector<mindspore::predict_c::Tensor *> &outputs,
                             const mindspore::predict_c::OpDef &opDef, const mindspore::predict_c::InnerContext *ctx,
                             const mindspore::predict_c::OpDesc &desc)
    : OpActivation(inputs, outputs, opDef, ctx, desc) {}

int HsigmoidUint8::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                        const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == 2);
  MS_ASSERT(quantArgs.at(0) != nullptr);
  inputScale = quantArgs.at(0)->scale;
  inputZeroPoint = quantArgs.at(0)->zeroPoint;
  MS_ASSERT(quantArgs.at(1) != nullptr);
  outputScale = quantArgs.at(1)->scale;
  outputZeroPoint = quantArgs.at(1)->zeroPoint;

  const double realMultiplier = inputScale / (outputScale * 5);
  MS_ASSERT(realMultiplier >= 0);
  QuantizeMultiplier(realMultiplier, &outputMultiplier, &outputLeftShift);

  const auto scale = outputScale;
  const auto zeroPoint = outputZeroPoint;
  auto quantize = [scale, zeroPoint](float f) { return zeroPoint + static_cast<int32_t>(round(f / scale)); };
  const int32_t qmin = std::numeric_limits<uint8_t>::min();
  const int32_t qmax = std::numeric_limits<uint8_t>::max();
  outputActivationMin = std::max(qmin, quantize(0.0));
  outputActivationMax = std::min(qmax, quantize(1.0));
  return RET_OK;
}

int HsigmoidUint8::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                           const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto input = inputs[0];

  size_t size = input->GetElementSize();
  auto input_data = reinterpret_cast<uint8_t *>(input->GetData());
  auto output_data = reinterpret_cast<uint8_t *>(outputs[0]->GetData());
  int c = 0;

  // Leftover loop: handle one value at a time with scalar code.
  for (; c < size; ++c) {
    int32_t input_val = input_data[c];
    input_val = input_val - inputZeroPoint;
    int32_t output_val = MultiplyByQuantizedMultiplier(input_val, outputMultiplier, outputLeftShift);
    output_val += (outputZeroPoint + static_cast<int32_t >(round(0.5/outputScale)));
    output_val = std::max(output_val, outputActivationMin);
    output_val = std::min(output_val, outputActivationMax);
    output_data[c] = static_cast<uint8_t>(output_val);
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
