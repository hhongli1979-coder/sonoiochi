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

#include "kernel/cpu/arm/fp32/convolution_winograd.h"
#include "kernel/cpu/arm/fp32/winograd_utils.h"

namespace mindspore::kernel {
void ConvolutionWinogradCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
}

inline void InputTransform(const float *intput_data, float *trans_input_data, int input_unit) {
  auto matrix_b = TransformMatrixGenerator(input_unit, input_unit);
  auto matrix_bt = TransformMatrixGenerator(input_unit, input_unit);
  // todo

  delete matrix_b;
  delete matrix_bt;
}

inline void FilterTransform(const float *weight_data, float *trans_weight_data, int kernel_unit, int input_unit) {
  // generate matrix_G && matrix_GT
  auto matrix_g = TransformMatrixGenerator(input_unit, kernel_unit);
  auto matrix_gt = TransformMatrixGenerator(kernel_unit, input_unit);
  ChooseMatrixG(matrix_g, matrix_gt);

  // trans_filter = G*g*GT (g represents weight_data)
  // separate into two steps ===> tmp = G*g ===> out = tmp * GT
  auto tmp_data = static_cast<float *>(malloc(input_unit * kernel_unit * sizeof(float)));
  bool row = true;
  // now we only support row-major matrix-multiply
  MatrixMultiply(reinterpret_cast<float *>(matrix_g->data), weight_data, tmp_data, input_unit, kernel_unit, kernel_unit,
                 row);
  MatrixMultiply(tmp_data, reinterpret_cast<float *>(matrix_gt->data), trans_weight_data, input_unit, kernel_unit,
                 input_unit, row);

  free(tmp_data);
  delete matrix_g;
  delete matrix_gt;
}

inline void OutputTransform(const float *gemm_out, float *output_data, int input_unit, int output_unit) {
  auto matrix_a = TransformMatrixGenerator(output_unit, input_unit);
  auto matrix_at = TransformMatrixGenerator(input_unit, output_unit);
  // todo

  delete matrix_a;
  delete matrix_at;
}

inline void Conv(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
                 ConvParameter *conv_param, int output_unit, int kernel_unit) {
  auto channel_in = conv_param->input_channel_;
  auto channel_out = conv_param->output_channel_;
  int input_unit = output_unit + kernel_unit - 1;

  // filter transform (can pre-calculate)
  auto trans_weight_data =
    static_cast<float *>(malloc(input_unit * input_unit * channel_in * channel_out * sizeof(float)));
  FilterTransform(weight_data, trans_weight_data, kernel_unit, input_unit);

  // input transform (online)
  auto trans_input_data =
    static_cast<float *>(malloc(input_unit * input_unit * channel_in * channel_out * sizeof(float)));
  InputTransform(input_data, trans_weight_data, input_unit);

  // gemm (Hadamard Product)
  auto gemm_out = static_cast<float *>(malloc(input_unit * input_unit * sizeof(float)));
  Gemm(trans_input_data, trans_weight_data, gemm_out, conv_param, bias_data);

  // output transform
  OutputTransform(gemm_out, output_data, input_unit, output_unit);

  // free tmp buffer
  free(trans_weight_data);
  free(trans_input_data);
  free(gemm_out);
}

bool ConvolutionWinogradCPUKernel::Launch(const std::vector<AddressPtr> &inputs,
                                          const std::vector<AddressPtr> &workspace,
                                          const std::vector<AddressPtr> &outputs) {
  auto input_addr = reinterpret_cast<float *>(inputs[0]->addr);
  auto weight_addr = reinterpret_cast<float *>(inputs[1]->addr);
  float *bias_addr;
  if (inputs.size() == 3) {
    bias_addr = reinterpret_cast<float *>(inputs[2]->addr);
  } else if (inputs.size() == 2) {
    size_t bias_size = conv_param_->output_channel_ * sizeof(float);
    auto zero_bias = static_cast<float *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float *>(outputs[0]->addr);
  int input_unit = 0, kernel_uint = 0;
  Conv(input_addr, weight_addr, bias_addr, output_addr, conv_param_, input_unit, kernel_uint);

  return true;
}
}  // namespace mindspore::kernel