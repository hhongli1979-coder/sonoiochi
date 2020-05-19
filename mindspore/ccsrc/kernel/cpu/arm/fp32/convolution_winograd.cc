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

inline void MatrixMultiply(const float *matrix_a, const float *matrix_b, float *matrix_c, int m, int k, int n,
                           bool row) {
  MS_EXCEPTION_IF_NULL(matrix_a);
  MS_EXCEPTION_IF_NULL(matrix_b);
  MS_EXCEPTION_IF_NULL(matrix_c);

  if (row) {
    //    MS_LOG("Three matrices are both row major.");
  }
  int count = 0;
  for (int h = 0; h < m; h++) {
    int h_offset = h * k;
    for (int w = 0; w < n; w++) {
      float res = 0;
      for (int i = 0; i < k; i++) {
        res += *(matrix_a + h_offset + i) * *(matrix_b + w + i * n);
      }
      *(matrix_c + count) = res;
      count++;
    }
  }
}

inline void InputTransform(const float *intput_data, float *trans_input_data, const float *matrix_b,
                           const float *matrix_bt, int input_unit) {

}

inline void FilterTransform(const float *weight_data, float *trans_weight_data, float *matrix_g, float *matrix_gt,
                            int kernel_unit, int input_unit) {
  // generate matrix_G && matrix_GT
  TransformMatrixGenerator(matrix_g, input_unit, kernel_unit);
  TransformMatrixGenerator(matrix_g, kernel_unit, input_unit);

  // trans_filter = G*g*GT (g represents weight_data)
  // seperate into two steps ===> tmp = G*g ===> out = tmp * GT
  auto tmp_data = static_cast<float *>(malloc(input_unit * kernel_unit * sizeof(float)));
  bool row = true;
  MatrixMultiply(matrix_g, weight_data, tmp_data, input_unit, kernel_unit, kernel_unit, row);
  MatrixMultiply(tmp_data, matrix_gt, trans_weight_data, input_unit, kernel_unit, input_unit, row);
  free(tmp_data);
}

inline void OutputTransform(const float *gemm_out, float *output_data, const float *matrix_a, const float *matrix_at,
                            int output_unit) {}

inline void Conv(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
                 ConvParameter *conv_param, int input_unit, int kernel_unit) {
  // filter transform
//  auto kernel_h = conv_param->kernel_h_;
  auto channel_in = conv_param->input_channel_;
  auto channel_out = conv_param->output_channel_;
  auto trans_weight_data =
    static_cast<float *>(malloc(input_unit * input_unit * channel_in * channel_out * sizeof(float)));
  auto matrix_g = static_cast<float *>(malloc(kernel_unit * input_unit * sizeof(float)));
  auto matrix_gt = static_cast<float *>(malloc(kernel_unit * input_unit * sizeof(float)));

  TransformMatrixGenerator(matrix_g, input_unit, kernel_unit);
  TransformMatrixGenerator(matrix_gt, kernel_unit, input_unit);
  FilterTransform(weight_data, trans_weight_data, matrix_g, matrix_gt, kernel_unit, input_unit);

  // input transform
  auto trans_input_data =
    static_cast<float *>(malloc(input_unit * input_unit * channel_in * channel_out * sizeof(float)));
  auto matrix_b = static_cast<float *>(malloc(input_unit * input_unit * sizeof(float)));
  auto matrix_bt = static_cast<float *>(malloc(input_unit * input_unit * sizeof(float)));
  InputTransform(input_data, trans_weight_data, matrix_b, matrix_bt, input_unit);

  // gemm
  auto gemm_out = static_cast<float *>(malloc(input_unit * input_unit * sizeof(float)));
  Gemm(trans_input_data, trans_weight_data, gemm_out, conv_param, bias_data);

  // output transform
  int output_unit = input_unit + kernel_unit - 1;
  auto matrix_a = static_cast<float *>(malloc(output_unit * input_unit * sizeof(float)));
  auto matrix_at = static_cast<float *>(malloc(input_unit * output_unit * sizeof(float)));
  OutputTransform(gemm_out, output_data, matrix_a, matrix_at, output_unit);

  // free buffer
  free(matrix_g);
  free(matrix_gt);
  free(trans_weight_data);
  free(matrix_b);
  free(matrix_bt);
  free(trans_input_data);
  free(matrix_a);
  free(matrix_at);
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