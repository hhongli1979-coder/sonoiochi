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

#include "avgPooling_uint8.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "csrc/operator/cpu/common/fixed_point.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
AvgPoolingUint8::AvgPoolingUint8(const Vector<mindspore::predict_c::Tensor *> &inputs,
                                 const Vector<mindspore::predict_c::Tensor *> &outputs,
                                 const mindspore::predict_c::OpDef &opDef, const mindspore::predict_c::InnerContext *ctx,
                                 const mindspore::predict_c::OpDesc &desc)
    : OpPooling(inputs, outputs, opDef, ctx, desc) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == 2);
  MS_ASSERT(quantArgs.at(1) != nullptr);
  outputScale = quantArgs.at(1)->scale;
  outputOffset = quantArgs.at(1)->zeroPoint;
}

static void AveragePool(const uint8_t *input_data, const Vector<int64_t> &input_dims, int stride_width,
                        int stride_height, int pad_width, int pad_height, int filter_width, int filter_height,
                        int outputActivationMin, int outputActivationMax, uint8_t *output_data,
                        const Vector<int64_t> &output_dims) {
  MS_ASSERT(outputActivationMin < outputActivationMax);
  MS_ASSERT(input_dims.at(0) == output_dims.at(0));
  MS_ASSERT(input_dims.at(1) == output_dims.at(1));
  const int inputBatches = input_dims.at(0);
  const int inputChannels = input_dims.at(1);
  const int inputHeight = input_dims.at(2);
  const int inputWidth = input_dims.at(3);
  const int outputHeight = output_dims.at(2);
  const int outputWidth = output_dims.at(3);

#define UNIT 4
  const int inputChannelUnits = UP_DIV(inputChannels, UNIT);
  const int inputChannelRound = ROUND_UP(inputChannels, UNIT);

  for (int batch = 0; batch < inputBatches; ++batch) {
    for (int out_y = 0; out_y < outputHeight; ++out_y) {
      for (int out_x = 0; out_x < outputWidth; ++out_x) {
        const int in_x_origin = (out_x * stride_width) - pad_width;
        const int in_y_origin = (out_y * stride_height) - pad_height;
        const int filter_x_start = std::max(0, -in_x_origin);
        const int filter_x_end = std::min(filter_width, inputWidth - in_x_origin);
        const int filter_y_start = std::max(0, -in_y_origin);
        const int filter_y_end = std::min(filter_height, inputHeight - in_y_origin);
        const int filter_count = (filter_x_end - filter_x_start) * (filter_y_end - filter_y_start);
        uint8_t *output_ptr = output_data + batch * outputHeight * outputWidth * inputChannelRound +
                              out_y * outputWidth * UNIT + out_x * UNIT;
#ifdef MS_USE_NEON
        uint16_t result_sub = filter_count / 2;
        uint16x4_t min_vec = vdup_n_u16(outputActivationMin);
        uint16x4_t max_vec = vdup_n_u16(outputActivationMax);
        uint16x8_t acc_reg;
        uint16_t acc[UNIT * 2];
        const uint8_t *input_ptr = input_data + batch * inputHeight * inputWidth * inputChannelRound +
                                   in_y_origin * inputWidth * UNIT + in_x_origin * UNIT;

        for (int channel = 0; channel < inputChannelUnits; channel++) {
          (void)memset(acc, 0, UNIT * 2 * sizeof(acc[0]));
          for (int fy = filter_y_start; fy < filter_y_end; fy++) {
            int fx = filter_x_start;
            acc_reg = vld1q_u16(acc);
            for (; fx < filter_x_end - 2; fx += 2) {
              const uint8_t *input_cur_ptr =
                input_ptr + channel * inputHeight * inputWidth * UNIT + fy * inputWidth * UNIT + fx * UNIT;
              uint8x8_t input_reg = vld1_u8(input_cur_ptr);
              acc_reg = vaddw_u8(acc_reg, input_reg);
            }
            vst1_u16(acc, vadd_u16(vget_high_u16(acc_reg), vget_low_u16(acc_reg)));
            for (; fx < filter_x_end; fx++) {
              const uint8_t *input_cur_ptr =
                input_ptr + channel * inputHeight * inputWidth * UNIT + fy * inputWidth * UNIT + fx * UNIT;
              for (int c = 0; c < UNIT; c++) {
                acc[c] += input_cur_ptr[c];
              }
            }
          }
          uint8_t *output_cur_ptr = output_ptr + channel * outputHeight * outputWidth * UNIT;
          uint16x4_t a = vdup_n_u16(0);
          for (int c = 0; c < UNIT; c++) {
            a[c] = (acc[c] + result_sub) / filter_count;
          }
          a = vmin_u16(a, max_vec);
          a = vmax_u16(a, min_vec);
          output_cur_ptr[0] = static_cast<uint8_t>(a[0]);
          output_cur_ptr[1] = static_cast<uint8_t>(a[1]);
          output_cur_ptr[2] = static_cast<uint8_t>(a[2]);
          output_cur_ptr[3] = static_cast<uint8_t>(a[3]);
        }
#else
        uint16_t acc[UNIT];
        const uint8_t *input_ptr = input_data + batch * inputHeight * inputWidth * inputChannelRound +
                                   in_y_origin * inputWidth * UNIT + in_x_origin * UNIT;

        for (int channel = 0; channel < inputChannelUnits; channel++) {
          (void)memset(acc, 0, UNIT * sizeof(acc[0]));
          for (int fy = filter_y_start; fy < filter_y_end; fy++) {
            for (int fx = filter_x_start; fx < filter_x_end; fx++) {
              const uint8_t *input_cur_ptr =
                input_ptr + channel * inputHeight * inputWidth * UNIT + fy * inputWidth * UNIT + fx * UNIT;
              for (int c = 0; c < UNIT; c++) {
                acc[c] += input_cur_ptr[c];
              }
            }
          }
          for (int c = 0; c < UNIT; c++) {
            uint16_t a = (acc[c] + filter_count / 2) / filter_count;
            a = std::max<uint16_t>(a, outputActivationMin);
            a = std::min<uint16_t>(a, outputActivationMax);
            output_ptr[channel * outputHeight * outputWidth * UNIT + c] = static_cast<uint8_t>(a);
          }
        }
#endif
      }
    }
  }
}

int AvgPoolingUint8::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs) {
  CalculateActivationRangeUint8(ActivationType_NO_ACTIVATION, outputOffset, outputScale, &outputActivationMin,
                                &outputActivationMax);
  auto input = inputs[0];
  auto output = outputs[0];

  MS_ASSERT(input->GetNDim() == 4);

  auto inDims = input->GetDims();
  int64_t inBatch = inDims[0];
  int64_t inRows = inDims[2];
  int64_t inCols = inDims[3];
  int64_t inChannel = inDims[1];

  const int64_t windowRows = windowH;
  const int64_t windowCols = windowW;
  const int64_t rowStride = strideH;
  const int64_t colStride = strideW;

  auto outDims = output->GetDims();
  int64_t outHeight = outDims[2];
  int64_t outWidth = outDims[3];

  switch (padMode) {
    case PadMode_VALID: {
      padUp = padDown = padLeft = padRight = 0;
      break;
    }
    case PadMode_SAME: {
      auto widthNeeded = (outWidth - 1) * colStride + windowCols - inCols;
      auto heightNeeded = (outHeight - 1) * rowStride + windowRows - inRows;
      padLeft = padRight = widthNeeded > 0 ? widthNeeded / 2 : 0;
      padUp = padDown = heightNeeded > 0 ? heightNeeded / 2 : 0;
      break;
    }
    default:
      break;
  }

  int64_t vec1[] = {inBatch, inChannel, inRows, inCols};
  inputDims = Vector<int64_t >(vec1, 4);
  int64_t vec2[] = {output->Batch(), output->Channel(), output->Height(), output->Width()};
  outputDims = Vector<int64_t >(vec2, 4);

  return RET_OK;
}

int AvgPoolingUint8::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                             const Vector<mindspore::predict_c::Tensor *> &outputs) {
  PreExecute(inputs, outputs);
  uint8_t *inputPtr = (uint8_t *)inputs[0]->GetData();
  uint8_t *outputPtr = (uint8_t *)outputs[0]->GetData();
  mindspore::predict_c::AveragePool(inputPtr, inputDims, strideW, strideH, padLeft, padUp, windowW, windowH,
                                  outputActivationMin, outputActivationMax, outputPtr, outputDims);
  auto ret = PostExecute(inputs, outputs, Format_NC4HW4);
  if (ret != RET_OK) {
    MS_LOGE("PostExecute failed");
    return ret;
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
