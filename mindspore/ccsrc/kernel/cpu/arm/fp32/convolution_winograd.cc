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

inline void FilterTransform(const float *weight_data, Packed *trans_weight, int kernel_unit, int input_unit,
                            ConvParameter *conv_param) {
  // original weight format : hwio
  auto channel_in = conv_param->input_channel_;
  auto channel_out = conv_param->output_channel_;
  int input_unit_square = input_unit * input_unit;

  // generate matrix_G && matrix_GT
  auto matrix_g = TransformMatrixGenerator(input_unit, kernel_unit);
  auto matrix_gt = TransformMatrixGenerator(kernel_unit, input_unit);
  ChooseMatrixG(matrix_g, matrix_gt);
  auto matrix_g_data = reinterpret_cast<float *>(matrix_g->data);
  auto matrix_gt_data = reinterpret_cast<float *>(matrix_gt->data);
  auto trans_weight_data = reinterpret_cast<float *>(trans_weight->data_);

  // trans_filter = G*g*GT (g represents weight_data)
  // separate into two steps ===> tmp = G*g ===> out = tmp * GT
  auto tmp_weight_data = reinterpret_cast<float *>(malloc(kernel_unit * kernel_unit * sizeof(float)));
  auto tmp_data = reinterpret_cast<float *>(malloc(input_unit * kernel_unit * sizeof(float)));
  auto trans_out_data = reinterpret_cast<float *>(malloc(input_unit * input_unit * sizeof(float)));
  bool row = true;

  int kernel_plane_stride = channel_in * channel_out;
  for (int i = 0; i < channel_out; i++) {
    int out_channel_block_num = i / BLOCK;
    int out_channel_block_res = i % BLOCK;
    int input_oz_offset = i;
    int output_oz_offset = out_channel_block_num * trans_weight->stride[1] + out_channel_block_res;
    for (int j = 0; j < channel_in; j++) {
      int in_channel_block_num = j / BLOCK;
      int in_channel_block_res = j % BLOCK;
      int input_iz_offset = input_oz_offset + j * channel_out;
      int output_iz_offset = output_oz_offset + in_channel_block_num * trans_weight->stride[2] +
                             in_channel_block_res * trans_weight->stride[3];
      for (int k = 0; k < kernel_unit * kernel_unit; k++) {
        int input_xy_offset = input_iz_offset + k * kernel_plane_stride;
        tmp_weight_data[k] = *(weight_data + input_xy_offset);
      }
      // now we only support row-major matrix-multiplys
      // tmp = G * g
      MatrixMultiply(matrix_g_data, tmp_weight_data, tmp_data, input_unit, kernel_unit, kernel_unit, row);
      // out = tmp * GT
      MatrixMultiply(tmp_data, matrix_gt_data, trans_out_data, input_unit, kernel_unit, input_unit, row);

      for (int z = 0; z < input_unit_square; z++) {
        int output_xy_offset = output_iz_offset + z * trans_weight->stride[0];
        *(trans_weight_data + output_xy_offset) = trans_out_data[z];
      }
    }
  }

  free(tmp_weight_data);
  free(tmp_data);
  free(trans_out_data);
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
                 ConvParameter *conv_param, int output_unit) {
  auto channel_in = conv_param->input_channel_;
  auto channel_out = conv_param->output_channel_;
  auto kernel_unit = conv_param->kernel_h_;
  int input_unit = output_unit + kernel_unit - 1;

  // filter transform (can pre-process)
  int in_channel_block_num = UP_DIV(channel_in, BLOCK);
  int out_channel_block_num = UP_DIV(channel_out, BLOCK);

  auto trans_weight = new Packed;
  auto data_size =
    input_unit * input_unit * in_channel_block_num * out_channel_block_num * BLOCK * BLOCK * sizeof(float);
  trans_weight->data_size = data_size;
  trans_weight->data_ = malloc(data_size);
  memset(trans_weight->data_, 0, data_size);
  auto trans_weight_data = reinterpret_cast<float *>(trans_weight->data_);
  trans_weight->n_dim = 5;
  trans_weight->shape[0] = input_unit * input_unit;
  trans_weight->shape[1] = out_channel_block_num;
  trans_weight->shape[2] = in_channel_block_num;
  trans_weight->shape[3] = BLOCK;
  trans_weight->shape[4] = BLOCK;

  for (int i = 0; i < trans_weight->n_dim - 1; i++) {
    int stride = 1;
    for (int j = i + 1; j < trans_weight->n_dim; j++) {
      stride *= trans_weight->shape[j];
    }
    trans_weight->stride[i] = stride;
  }

  FilterTransform(weight_data, trans_weight, kernel_unit, input_unit, conv_param);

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
  delete trans_weight;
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
  // todo output_unit comes from SelectOutputUnit function
  int output_unit = 0;
  Conv(input_addr, weight_addr, bias_addr, output_addr, conv_param_, output_unit);

  return true;
}
}  // namespace mindspore::kernel