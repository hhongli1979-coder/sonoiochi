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

static inline void SufficientInputUnit(const float *input_data, float *tmp_data, float *trans_input_data, int input_unit,
                                 int in_channel_block_num, InputTransformUnitFunc trans_func) {
  for (int i = 0; i < in_channel_block_num; i++) {
    for (int j = 0; j < input_unit; j++) {
      trans_func(input_data, tmp_data, BLOCK, BLOCK);
    }  // tmp = BT * b loop

    for (int j = 0; j < input_unit; j++) {
      trans_func(tmp_data, trans_input_data, BLOCK, BLOCK);
    }  // out = tmp * B loop
  }    // in_channel_block_num loop
}

static inline void InsufficientInputUnit(const float *input_data, float *tmp_data, float *trans_input_data,
                                        int input_unit, int in_channel_block_num, InputTransformUnitFunc trans_func) {
  for (int i = 0; i < in_channel_block_num; i++) {
    for (int j = 0; j < input_unit; j++) {
      trans_func(input_data, tmp_data, BLOCK, BLOCK);
    }  // tmp = BT * b loop

    for (int j = 0; j < input_unit; j++) {
      trans_func(tmp_data, trans_input_data, BLOCK, BLOCK);
    }  // out = tmp * B loop
  }    // in_channel_block_num loop
}

static inline void InputTransform(const float *input_data, Packed *trans_input, int input_unit, int output_unit,
                                  int in_channel_block_num, int out_w_block_num, int out_cal_num,
                                  ConvParameter *conv_param) {
  // choose input transformer function (4x4 unit or 8x8 unit)
  InputTransformUnitFunc trans_func = GetInputTransFunc(input_unit);

  // generate transform matrix
  auto matrix_b = TransformMatrixGenerator(input_unit, input_unit);
  auto matrix_bt = TransformMatrixGenerator(input_unit, input_unit);

  int pad_h = conv_param->pad_h_;
  int pad_w = conv_param->pad_w_;
  int input_h = conv_param->input_h_;
  int input_w = conv_param->input_w_;

  auto trans_input_data = reinterpret_cast<float *>(trans_input->data_);
  for (int i = 0; i < out_cal_num; i++) {
    int out_tile_index = i * TILE_NUM;
    int cal_num = out_cal_num - i * TILE_NUM;
    cal_num = cal_num > TILE_NUM ? TILE_NUM : cal_num;

    // to store tmp data
    auto tmp_data = reinterpret_cast<float *>(
      malloc(cal_num * in_channel_block_num * BLOCK * input_unit * input_unit * sizeof(float)));

    for (int j = 0; j < cal_num; j++) {  // actual tiled number
      out_tile_index += j;
      int src_x_s = (out_tile_index % out_w_block_num) * output_unit - pad_w;
      int src_y_s = (out_tile_index / out_w_block_num) * output_unit - pad_h;
      int interval_x_s = src_x_s > 0 ? 0 : -src_x_s;
      int interval_y_s = src_y_s > 0 ? 0 : -src_y_s;

      int src_x_e = src_x_s + input_unit;
      int src_y_e = src_y_s + input_unit;
      int interval_x_e = src_x_e < input_w ? input_unit : (input_w - src_x_s);
      int interval_y_e = src_y_e < input_h ? input_unit : (input_h - src_y_s);

      // calculate actual compute stride
      int interval_x = interval_x_e - interval_x_s;
      int interval_y = interval_y_e - interval_y_s;

      if (interval_x == input_unit && interval_y == input_unit) {
        SufficientInputUnit(input_data, tmp_data, trans_input_data, input_unit, in_channel_block_num, trans_func);
      } else {
        InsufficientInputUnit(input_data, tmp_data, trans_input_data, input_unit, in_channel_block_num, trans_func);
      }
    }  // cal_tile_num loop
  }    // out_cal_block loop

  delete matrix_b;
  delete matrix_bt;
}

static inline void FilterTransform(const float *weight_data, Packed *trans_weight, int kernel_unit, int input_unit,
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
    int output_oz_offset = out_channel_block_num * trans_weight->stride_[1] + out_channel_block_res;
    for (int j = 0; j < channel_in; j++) {
      int in_channel_block_num = j / BLOCK;
      int in_channel_block_res = j % BLOCK;
      int input_iz_offset = input_oz_offset + j * channel_out;
      int output_iz_offset = output_oz_offset + in_channel_block_num * trans_weight->stride_[2] +
                             in_channel_block_res * trans_weight->stride_[3];
      for (int k = 0; k < kernel_unit * kernel_unit; k++) {
        int input_xy_offset = input_iz_offset + k * kernel_plane_stride;
        tmp_weight_data[k] = *(weight_data + input_xy_offset);
      }
      // now we only support row-major matrix-multiply
      // tmp = G * g
      MatrixMultiply(matrix_g_data, tmp_weight_data, tmp_data, input_unit, kernel_unit, kernel_unit, row);
      // out = tmp * GT
      MatrixMultiply(tmp_data, matrix_gt_data, trans_out_data, input_unit, kernel_unit, input_unit, row);

      for (int z = 0; z < input_unit_square; z++) {
        int output_xy_offset = output_iz_offset + z * trans_weight->stride_[0];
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

static inline void OutputTransform(const float *gemm_out, float *output_data, int input_unit, int output_unit) {
  auto matrix_a = TransformMatrixGenerator(output_unit, input_unit);
  auto matrix_at = TransformMatrixGenerator(input_unit, output_unit);
  // todo

  delete matrix_a;
  delete matrix_at;
}

static inline void FilterTransPrepare(Packed *trans_matrix, int unit, int in_channel_block_num,
                                      int out_channel_block_num) {
  auto trans_matrix_data_size =
    unit * unit * in_channel_block_num * out_channel_block_num * BLOCK * BLOCK * sizeof(float);
  trans_matrix->data_size_ = trans_matrix_data_size;
  trans_matrix->data_ = malloc(trans_matrix_data_size);
  memset(trans_matrix->data_, 0, trans_matrix_data_size);

  trans_matrix->n_dim_ = 5;
  trans_matrix->shape_[0] = unit * unit;
  trans_matrix->shape_[1] = out_channel_block_num;
  trans_matrix->shape_[2] = in_channel_block_num;
  trans_matrix->shape_[3] = BLOCK;
  trans_matrix->shape_[4] = BLOCK;

  for (int i = 0; i < trans_matrix->n_dim_ - 1; i++) {
    int stride = 1;
    for (int j = i + 1; j < trans_matrix->n_dim_; j++) {
      stride *= trans_matrix->shape_[j];
    }
    trans_matrix->stride_[i] = stride;
  }
}

static inline void InputTransPrepare(Packed *trans_matrix, int out_cal_num, int input_unit, int in_channel_block_num) {
  int unit_square = input_unit * input_unit;
  auto trans_matrix_data_size = out_cal_num * TILE_NUM * in_channel_block_num * unit_square * BLOCK * sizeof(float);
  trans_matrix->data_size_ = trans_matrix_data_size;
  trans_matrix->data_ = malloc(trans_matrix_data_size);
  memset(trans_matrix->data_, 0, trans_matrix_data_size);

  trans_matrix->n_dim_ = 5;
  trans_matrix->shape_[0] = out_cal_num;
  trans_matrix->shape_[1] = TILE_NUM;
  trans_matrix->shape_[2] = in_channel_block_num;
  trans_matrix->shape_[3] = unit_square;
  trans_matrix->shape_[4] = BLOCK;

  for (int i = 0; i < trans_matrix->n_dim_ - 1; i++) {
    int stride = 1;
    for (int j = i + 1; j < trans_matrix->n_dim_; j++) {
      stride *= trans_matrix->shape_[j];
    }
    trans_matrix->stride_[i] = stride;
  }
}

inline void Conv(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
                 ConvParameter *conv_param, int output_unit) {
  auto channel_in = conv_param->input_channel_;
  auto channel_out = conv_param->output_channel_;
  auto out_h = conv_param->output_h_;
  auto out_w = conv_param->output_w_;
  auto kernel_unit = conv_param->kernel_h_;
  int input_unit = output_unit + kernel_unit - 1;
  int in_channel_block_num = UP_DIV(channel_in, BLOCK);
  int out_channel_block_num = UP_DIV(channel_out, BLOCK);

  // filter transform (can pre-process)
  auto trans_weight = new Packed;
  FilterTransPrepare(trans_weight, input_unit, in_channel_block_num, out_channel_block_num);
  FilterTransform(weight_data, trans_weight, kernel_unit, input_unit, conv_param);

  // input transform (online)
  int out_w_block_num = UP_DIV(out_w, output_unit);
  int out_h_block_num = UP_DIV(out_h, output_unit);
  int out_cal_plane = out_h_block_num * out_w_block_num;
  int out_cal_num = UP_DIV(out_cal_plane, TILE_NUM);
  auto trans_input = new Packed;
  InputTransPrepare(trans_input, out_cal_num, input_unit, in_channel_block_num);
  InputTransform(input_data, trans_input, input_unit, output_unit, in_channel_block_num, out_w_block_num, out_cal_num,
                 conv_param);

  // gemm
  // todo
  auto trans_weight_data = reinterpret_cast<float *>(trans_weight->data_);
  auto trans_input_data = reinterpret_cast<float *>(trans_input->data_);
  auto gemm_out = static_cast<float *>(malloc(input_unit * input_unit * sizeof(float)));
  Gemm(trans_input_data, trans_weight_data, gemm_out, conv_param, bias_data);

  // output transform
  OutputTransform(gemm_out, output_data, input_unit, output_unit);

  // free tmp buffer
  delete trans_weight;
  delete trans_input;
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