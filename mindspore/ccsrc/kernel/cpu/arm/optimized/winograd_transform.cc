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

#include "kernel/cpu/arm/optimized/winograd_transform.h"

namespace mindspore::kernel {
// fp32 conv winograd
void WinogradFilterTransPrepare(Packed *trans_matrix, int unit, int in_channel_block_num, int out_channel_block_num) {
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

void WinogradInputTransPrepare(Packed *trans_matrix, InputTransFucParam *input_trans_func_param,
                               ConvParameter *conv_param, int output_unit) {
  int out_w_block_num = UP_DIV(conv_param->output_w_, output_unit);
  int out_h_block_num = UP_DIV(conv_param->output_h_, output_unit);
  int out_cal_plane = out_h_block_num * out_w_block_num;
  int out_cal_num = UP_DIV(out_cal_plane, TILE_NUM);
  int input_unit = output_unit + conv_param->kernel_h_ - 1;
  int in_channel_block_num = UP_DIV(conv_param->input_channel_, BLOCK);

  input_trans_func_param->in_channel_ = conv_param->input_channel_;
  input_trans_func_param->in_channel_block_num_ = in_channel_block_num;
  input_trans_func_param->input_unit_ = input_unit;
  input_trans_func_param->input_h_ = conv_param->input_h_;
  input_trans_func_param->input_w_ = conv_param->input_w_;
  input_trans_func_param->pad_h_ = conv_param->pad_h_;
  input_trans_func_param->pad_w_ = conv_param->pad_w_;
  input_trans_func_param->output_unit_ = output_unit;
  input_trans_func_param->out_cal_num_ = out_cal_num;
  input_trans_func_param->out_w_block_num_ = out_w_block_num;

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

void WinogradOutputTransPrepare(OutputTransFucParam *out_trans_func_param, ConvParameter *conv_param, int output_unit) {
  int input_unit = output_unit + conv_param->kernel_h_ - 1;
  int out_channel_block_num = UP_DIV(conv_param->output_channel_, BLOCK);
  int out_w_block_num = UP_DIV(conv_param->output_w_, output_unit);
  int out_h_block_num = UP_DIV(conv_param->output_h_, output_unit);
  int out_cal_plane = out_h_block_num * out_w_block_num;
  int out_cal_num = UP_DIV(out_cal_plane, TILE_NUM);

  out_trans_func_param->out_channel_ = conv_param->output_channel_;
  out_trans_func_param->out_channel_block_num_ = out_channel_block_num;
  out_trans_func_param->input_unit_ = input_unit;
  out_trans_func_param->output_h_ = conv_param->output_h_;
  out_trans_func_param->output_w_ = conv_param->output_w_;
  out_trans_func_param->output_unit_ = output_unit;
  out_trans_func_param->output_unit_num_ = out_w_block_num;
  out_trans_func_param->out_cal_num_ = out_cal_num;
}

void WinogradSufficientInputUnit(const float *input_data, float *tmp_data, float *trans_input_data,
                                 InputTransFucParam *input_trans_fuc_param, InputTransformUnitFunc trans_func) {
  auto in_channel_block_num = input_trans_fuc_param->in_channel_block_num_;
  auto in_channel = input_trans_fuc_param->in_channel_;
  auto input_w = input_trans_fuc_param->input_w_;
  auto input_unit = input_trans_fuc_param->input_unit_;
  auto out_z_step = input_trans_fuc_param->out_z_step_;
  auto src_per_compute_unit_offset_ = input_trans_fuc_param->src_per_compute_unit_offset_;
  auto dst_per_compute_unit_offset_ = input_trans_fuc_param->dst_per_compute_unit_offset_;

  for (int i = 0; i < in_channel_block_num; i++) {
    int scr_offset = src_per_compute_unit_offset_ + i * BLOCK;
    for (int j = 0; j < input_unit; j++) {
      auto src_ptr = input_data + scr_offset + j * in_channel * input_w;
      auto dst_ptr = tmp_data + j * BLOCK;
      trans_func(src_ptr, dst_ptr, 1, BLOCK * input_unit);
    }  // tmp = BT * b loop

    int dst_offset = dst_per_compute_unit_offset_ + i * out_z_step;
    int unit_step = out_z_step * in_channel_block_num;
    for (int j = 0; j < input_unit; j++) {
      auto src_ptr = tmp_data + j * BLOCK * input_unit;
      auto dst_ptr = trans_input_data + dst_offset + j * unit_step;
      trans_func(src_ptr, dst_ptr, BLOCK, unit_step * input_unit);
    }  // out = tmp * B loop
  }    // in_channel_block_num loop
}

void WinogradInsufficientInputUnit(const float *input_data, float *insufficient_tmp_data, float *tmp_data,
                                   float *trans_input_data, InputTransFucParam *input_trans_fuc_param,
                                   InputTransformUnitFunc trans_func) {
  auto in_channel_block_num = input_trans_fuc_param->in_channel_block_num_;
  auto in_channel = input_trans_fuc_param->in_channel_;
  auto input_w = input_trans_fuc_param->input_w_;
  auto input_unit = input_trans_fuc_param->input_unit_;
  auto out_z_step = input_trans_fuc_param->out_z_step_;
  auto src_per_compute_unit_offset_ = input_trans_fuc_param->src_per_compute_unit_offset_;
  auto dst_per_compute_unit_offset_ = input_trans_fuc_param->dst_per_compute_unit_offset_;
  auto interval_x_s = input_trans_fuc_param->interval_x_s_;
  auto interval_x_e = input_trans_fuc_param->interval_x_e_;
  auto interval_y_s = input_trans_fuc_param->interval_y_s_;
  auto interval_y_e = input_trans_fuc_param->interval_y_e_;

  for (int i = 0; i < in_channel_block_num; i++) {
    int src_offset = src_per_compute_unit_offset_ + i * BLOCK;
    for (int k = interval_y_s; k < interval_y_e; k++) {
      int src_offset_2 = src_offset + k * input_w * in_channel;
      int dst_offset = k * input_unit * BLOCK;
      for (int j = interval_x_s; j < interval_x_e; j++) {
        int src_offset_3 = src_offset_2 + j * in_channel;
        int dst_offset_2 = dst_offset + j * BLOCK;
        auto src_ptr = input_data + src_offset_3;
        auto dst_ptr = insufficient_tmp_data + dst_offset_2;
        memcpy(dst_ptr, src_ptr, BLOCK * sizeof(float));
      }
    }

    for (int j = 0; j < input_unit; j++) {
      auto src_ptr = insufficient_tmp_data + j * input_unit * BLOCK;
      auto dst_ptr = tmp_data + j * BLOCK;
      trans_func(src_ptr, dst_ptr, BLOCK, BLOCK * input_unit);
    }  // tmp = BT * b loop

    int dst_offset = dst_per_compute_unit_offset_ + i * out_z_step;
    int unit_step = out_z_step * in_channel_block_num;
    for (int j = 0; j < input_unit; j++) {
      auto src_ptr = tmp_data + j * BLOCK * input_unit;
      auto dst_ptr = trans_input_data + dst_offset + j * unit_step;
      trans_func(src_ptr, dst_ptr, BLOCK, unit_step * input_unit);
    }  // out = tmp * B loop
  }    // in_channel_block_num loop
}

void WinogradSufficientOutputUnit(const float *gemm_out, float *output_data, float *tmp_data,
                                  OutputTransFucParam *out_trans_func_param, OutputTransformUnitFunc trans_func) {
  auto out_channel_block_num = out_trans_func_param->out_channel_block_num_;
  auto input_unit = out_trans_func_param->input_unit_;
  auto output_unit = out_trans_func_param->output_unit_;
  auto output_w = out_trans_func_param->output_w_;
  auto src_per_compute_unit_offset = out_trans_func_param->src_per_compute_unit_offset_;
  auto dst_per_compute_unit_offset = out_trans_func_param->dst_per_compute_unit_offset_;
  auto input_z_step = out_trans_func_param->input_z_step_;
  auto out_z_step = out_trans_func_param->out_z_step_;
  auto interval_y = out_trans_func_param->interval_y_;
  int unit_step = input_z_step * out_channel_block_num;

  for (int i = 0; i < out_channel_block_num; i++) {
    int src_offset = src_per_compute_unit_offset + i * input_z_step;
    for (int j = 0; j < input_unit; j++) {
      auto src_ptr = gemm_out + src_offset + j * unit_step;
      auto dst_ptr = tmp_data + j * output_unit * BLOCK;
      trans_func(src_ptr, dst_ptr, input_unit * unit_step, BLOCK);
    }
    int dst_offset = dst_per_compute_unit_offset + i * out_z_step;
    for (int j = 0; j < interval_y; j++) {
      auto src_ptr = tmp_data + j * BLOCK;
      auto dst_ptr = output_data + dst_offset + j * output_w * BLOCK;
      trans_func(src_ptr, dst_ptr, output_unit, BLOCK);
    }
  }
}

void WinogradInSufficientOutputUnit(const float *gemm_out, float *output_data, float *insufficient_tmp_data,
                                    float *tmp_data, OutputTransFucParam *out_trans_func_param,
                                    OutputTransformUnitFunc trans_func) {
  auto out_channel_block_num = out_trans_func_param->out_channel_block_num_;
  auto out_channel = out_trans_func_param->out_channel_;
  auto input_unit = out_trans_func_param->input_unit_;
  auto output_unit = out_trans_func_param->output_unit_;
  auto output_w = out_trans_func_param->output_w_;
  auto src_per_compute_unit_offset = out_trans_func_param->src_per_compute_unit_offset_;
  auto dst_per_compute_unit_offset = out_trans_func_param->dst_per_compute_unit_offset_;
  auto input_z_step = out_trans_func_param->input_z_step_;
  auto out_z_step = out_trans_func_param->out_z_step_;
  auto interval_y = out_trans_func_param->interval_y_;
  int unit_step = input_z_step * out_channel_block_num;
  int point_num = interval_y * BLOCK;

  for (int i = 0; i < out_channel; i++) {
    int src_offset = src_per_compute_unit_offset + i * input_z_step;
    for (int j = 0; j < input_unit; j++) {
      auto src_ptr = gemm_out + src_offset + j * unit_step;
      auto dst_ptr = tmp_data + j * output_unit * BLOCK;
      trans_func(src_ptr, dst_ptr, input_unit * unit_step, BLOCK);
    }
    int dst_offset = dst_per_compute_unit_offset + i * out_z_step;
    for (int j = 0; j < interval_y; j++) {
      auto src_ptr = tmp_data + j * BLOCK;
      auto dst_ptr = insufficient_tmp_data + j * output_unit * BLOCK;
      trans_func(src_ptr, dst_ptr, output_unit, BLOCK);
    }
    // memory copy to real destination address
    for (int j = 0; j < interval_y; j++) {
      int src_step = j * output_unit * BLOCK;
      int dst_step = dst_offset + j * output_w * BLOCK;
      auto src_ptr = insufficient_tmp_data + src_step;
      auto dst_ptr = output_data + dst_step;
      memcpy(dst_ptr, src_ptr, point_num * sizeof(float));
    }
  }
}

void WinogradInputTransform(const float *input_data, Packed *trans_input, float *tmp_data, float *insufficient_tmp_data,
                            InputTransFucParam *input_trans_fuc_param) {
  int input_unit = input_trans_fuc_param->input_unit_;
  int output_unit = input_trans_fuc_param->output_unit_;
  int out_cal_num = input_trans_fuc_param->out_cal_num_;
  int out_w_block_num = input_trans_fuc_param->out_w_block_num_;
  int in_channel = input_trans_fuc_param->in_channel_;
  int pad_h = input_trans_fuc_param->pad_h_;
  int pad_w = input_trans_fuc_param->pad_w_;
  int input_h = input_trans_fuc_param->input_h_;
  int input_w = input_trans_fuc_param->input_w_;

  // choose input transformer function (4x4 unit or 8x8 unit)
  InputTransformUnitFunc trans_func = GetInputTransFunc(input_unit);

  auto trans_input_data = reinterpret_cast<float *>(trans_input->data_);
  for (int i = 0; i < out_cal_num; i++) {
    int out_tile_index = i * TILE_NUM;
    int cal_num = out_cal_num - i * TILE_NUM;
    cal_num = cal_num > TILE_NUM ? TILE_NUM : cal_num;
    input_trans_fuc_param->out_z_step_ = cal_num * BLOCK;

    for (int j = 0; j < cal_num; j++) {  // actual tiled number
      out_tile_index++;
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

      // input format : NHWC
      input_trans_fuc_param->src_per_compute_unit_offset_ = (src_x_s + src_y_s * input_w) * in_channel;
      input_trans_fuc_param->dst_per_compute_unit_offset_ = j * BLOCK;
      input_trans_fuc_param->interval_x_s_ = interval_x_s;
      input_trans_fuc_param->interval_x_e_ = interval_x_e;
      input_trans_fuc_param->interval_y_s_ = interval_y_s;
      input_trans_fuc_param->interval_y_e_ = interval_y_e;

      if (interval_x == input_unit && interval_y == input_unit) {
        WinogradSufficientInputUnit(input_data, tmp_data, trans_input_data, input_trans_fuc_param, trans_func);
      } else {
        WinogradInsufficientInputUnit(input_data, insufficient_tmp_data, tmp_data, trans_input_data,
                                      input_trans_fuc_param, trans_func);
      }
    }  // cal_tile_num loop
  }    // out_cal_block loop
}

void WinogradFilterTransform(const float *weight_data, Packed *trans_weight, int kernel_unit, int input_unit,
                             ConvParameter *conv_param) {
  // original weight format : hwio
  auto channel_in = conv_param->input_channel_;
  auto channel_out = conv_param->output_channel_;
  int input_unit_square = input_unit * input_unit;

  // generate matrix_G && matrix_GT
  auto matrix_g = TransformMatrixGenerator(input_unit, kernel_unit);
  auto matrix_gt = TransformMatrixGenerator(kernel_unit, input_unit);
  ChooseMatrixG(matrix_g, matrix_gt);
  auto matrix_g_data = reinterpret_cast<float *>(matrix_g->data_);
  auto matrix_gt_data = reinterpret_cast<float *>(matrix_gt->data_);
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

void WinogradOutputTransform(const float *gemm_out, float *tmp_out_data, float *tmp_data, float *insufficient_tmp_data,
                             OutputTransFucParam *out_trans_func_param) {
  auto output_unit = out_trans_func_param->output_unit_;
  auto output_unit_num = out_trans_func_param->output_unit_num_;
  auto out_cal_num = out_trans_func_param->out_cal_num_;
  auto output_h = out_trans_func_param->output_h_;
  auto output_w = out_trans_func_param->output_w_;
  auto input_unit = out_trans_func_param->input_unit_;

  // choose input transformer function (4x4 unit or 8x8 unit)
  OutputTransformUnitFunc trans_func = GetOutputTransFunc(input_unit, output_unit);

  for (int i = 0; i < out_cal_num; i++) {
    int out_tile_index = i * TILE_NUM;
    int cal_num = out_cal_num - i * TILE_NUM;
    cal_num = cal_num > TILE_NUM ? TILE_NUM : cal_num;
    out_trans_func_param->out_z_step_ = output_h * output_w * BLOCK;
    out_trans_func_param->input_z_step_ = cal_num * BLOCK;

    for (int j = 0; j < cal_num; j++) {
      out_tile_index++;
      int src_x_s = (out_tile_index % output_unit_num) * output_unit;
      int src_y_s = (out_tile_index / output_unit_num) * output_unit;
      int interval_x = (src_x_s + output_unit) > output_w ? (output_w - src_x_s) : output_unit;
      int interval_y = (src_y_s + output_unit) > output_h ? (output_h - src_y_s) : output_unit;

      out_trans_func_param->interval_x_ = interval_x;
      out_trans_func_param->interval_y_ = interval_y;
      out_trans_func_param->src_per_compute_unit_offset_ = j * BLOCK;
      // todo
      out_trans_func_param->dst_per_compute_unit_offset_ = (src_x_s + src_y_s * output_w) * BLOCK;
      if (interval_x == output_unit && interval_y == output_unit) {
        WinogradSufficientOutputUnit(gemm_out, tmp_out_data, tmp_data, out_trans_func_param, trans_func);
      } else {
        WinogradInSufficientOutputUnit(gemm_out, tmp_out_data, insufficient_tmp_data, tmp_data, out_trans_func_param,
                                       trans_func);
      }
    }
  }
}

// fp32 conv3x3
void Conv3x3InputUnit(const float *tmp_data, float *trans_input_data, size_t step) {
#ifdef ENABLE_ARM
  float32x4_t d00 = vld1q_f32(tmp_data);
  float32x4_t d01 = vld1q_f32(tmp_data + 4);
  float32x4_t d02 = vld1q_f32(tmp_data + 2 * 4);
  float32x4_t d03 = vld1q_f32(tmp_data + 3 * 4);

  float32x4_t d10 = vld1q_f32(tmp_data + 4 * 4);
  float32x4_t d11 = vld1q_f32(tmp_data + 5 * 4);
  float32x4_t d12 = vld1q_f32(tmp_data + 6 * 4);
  float32x4_t d13 = vld1q_f32(tmp_data + 7 * 4);

  float32x4_t d20 = vld1q_f32(tmp_data + 8 * 4);
  float32x4_t d21 = vld1q_f32(tmp_data + 9 * 4);
  float32x4_t d22 = vld1q_f32(tmp_data + 10 * 4);
  float32x4_t d23 = vld1q_f32(tmp_data + 11 * 4);

  float32x4_t d30 = vld1q_f32(tmp_data + 12 * 4);
  float32x4_t d31 = vld1q_f32(tmp_data + 13 * 4);
  float32x4_t d32 = vld1q_f32(tmp_data + 14 * 4);
  float32x4_t d33 = vld1q_f32(tmp_data + 15 * 4);

  float32x4_t t00 = vsubq_f32(d00, d20);
  float32x4_t t01 = vsubq_f32(d01, d21);
  float32x4_t t02 = vsubq_f32(d02, d22);
  float32x4_t t03 = vsubq_f32(d03, d23);

  float32x4_t t10 = vaddq_f32(d10, d20);
  float32x4_t t11 = vaddq_f32(d11, d21);
  float32x4_t t12 = vaddq_f32(d12, d22);
  float32x4_t t13 = vaddq_f32(d13, d23);

  float32x4_t t20 = vsubq_f32(d20, d10);
  float32x4_t t21 = vsubq_f32(d21, d11);
  float32x4_t t22 = vsubq_f32(d22, d12);
  float32x4_t t23 = vsubq_f32(d23, d13);

  float32x4_t t30 = vsubq_f32(d10, d30);
  float32x4_t t31 = vsubq_f32(d11, d31);
  float32x4_t t32 = vsubq_f32(d12, d32);
  float32x4_t t33 = vsubq_f32(d13, d33);

  float32x4_t m00 = vsubq_f32(t00, t02);
  float32x4_t m01 = vaddq_f32(t01, t02);
  float32x4_t m02 = vsubq_f32(t02, t01);
  float32x4_t m03 = vsubq_f32(t01, t03);

  float32x4_t m10 = vsubq_f32(t10, t12);
  float32x4_t m11 = vaddq_f32(t11, t12);
  float32x4_t m12 = vsubq_f32(t12, t11);
  float32x4_t m13 = vsubq_f32(t11, t13);

  float32x4_t m20 = vsubq_f32(t20, t22);
  float32x4_t m21 = vaddq_f32(t21, t22);
  float32x4_t m22 = vsubq_f32(t22, t21);
  float32x4_t m23 = vsubq_f32(t21, t23);

  float32x4_t m30 = vsubq_f32(t30, t32);
  float32x4_t m31 = vaddq_f32(t31, t32);
  float32x4_t m32 = vsubq_f32(t32, t31);
  float32x4_t m33 = vsubq_f32(t31, t33);

  vst1q_f32(trans_input_data, m00);
  vst1q_f32(trans_input_data + 4, m01);
  vst1q_f32(trans_input_data + 2 * 4, m02);
  vst1q_f32(trans_input_data + 3 * 4, m03);

  vst1q_f32(trans_input_data + 4 * 4, m10);
  vst1q_f32(trans_input_data + 5 * 4, m11);
  vst1q_f32(trans_input_data + 6 * 4, m12);
  vst1q_f32(trans_input_data + 7 * 4, m13);

  vst1q_f32(trans_input_data + step, m20);
  vst1q_f32(trans_input_data + step + 4, m21);
  vst1q_f32(trans_input_data + step + 2 * 4, m22);
  vst1q_f32(trans_input_data + step + 3 * 4, m23);

  vst1q_f32(trans_input_data + step + 4 * 4, m30);
  vst1q_f32(trans_input_data + step + 5 * 4, m31);
  vst1q_f32(trans_input_data + step + 6 * 4, m32);
  vst1q_f32(trans_input_data + step + 7 * 4, m33);
#else
  for (int i = 0; i < C4NUM; i++) {
    const float *local_ptr = tmp_data + i;
    float d00 = local_ptr[0];
    float d01 = (local_ptr + C4NUM)[0];
    float d02 = (local_ptr + 2 * C4NUM)[0];
    float d03 = (local_ptr + 3 * C4NUM)[0];

    float d10 = (local_ptr + 4 * C4NUM)[0];
    float d11 = (local_ptr + 5 * C4NUM)[0];
    float d12 = (local_ptr + 6 * C4NUM)[0];
    float d13 = (local_ptr + 7 * C4NUM)[0];

    float d20 = (local_ptr + 8 * C4NUM)[0];
    float d21 = (local_ptr + 9 * C4NUM)[0];
    float d22 = (local_ptr + 10 * C4NUM)[0];
    float d23 = (local_ptr + 11 * C4NUM)[0];

    float d30 = (local_ptr + 12 * C4NUM)[0];
    float d31 = (local_ptr + 13 * C4NUM)[0];
    float d32 = (local_ptr + 14 * C4NUM)[0];
    float d33 = (local_ptr + 15 * C4NUM)[0];

    float t00 = d00 - d20;
    float t01 = d01 - d21;
    float t02 = d02 - d22;
    float t03 = d03 - d23;

    float t10 = d10 + d20;
    float t11 = d11 + d21;
    float t12 = d12 + d22;
    float t13 = d13 + d23;

    float t20 = d20 - d10;
    float t21 = d21 - d11;
    float t22 = d22 - d12;
    float t23 = d23 - d13;

    float t30 = d10 - d30;
    float t31 = d11 - d31;
    float t32 = d12 - d32;
    float t33 = d13 - d33;

    float m00 = t00 - t02;
    float m01 = t01 + t02;
    float m02 = t02 - t01;
    float m03 = t01 - t03;

    float m10 = t10 - t12;
    float m11 = t11 + t12;
    float m12 = t12 - t11;
    float m13 = t11 - t13;

    float m20 = t20 - t22;
    float m21 = t21 + t22;
    float m22 = t22 - t21;
    float m23 = t21 - t23;

    float m30 = t30 - t32;
    float m31 = t31 + t32;
    float m32 = t32 - t31;
    float m33 = t31 - t33;

    (trans_input_data + i)[0] = m00;
    (trans_input_data + i + C4NUM)[0] = m01;
    (trans_input_data + i + 2 * C4NUM)[0] = m02;
    (trans_input_data + i + 3 * C4NUM)[0] = m03;

    (trans_input_data + i + 4 * C4NUM)[0] = m10;
    (trans_input_data + i + 5 * C4NUM)[0] = m11;
    (trans_input_data + i + 6 * C4NUM)[0] = m12;
    (trans_input_data + i + 7 * C4NUM)[0] = m13;

    (trans_input_data + i + step)[0] = m20;
    (trans_input_data + i + step + C4NUM)[0] = m21;
    (trans_input_data + i + step + 2 * C4NUM)[0] = m22;
    (trans_input_data + i + step + 3 * C4NUM)[0] = m23;

    (trans_input_data + i + step + 4 * C4NUM)[0] = m30;
    (trans_input_data + i + step + 5 * C4NUM)[0] = m31;
    (trans_input_data + i + step + 6 * C4NUM)[0] = m32;
    (trans_input_data + i + step + 7 * C4NUM)[0] = m33;
  }
#endif
}

void Conv3x3InputTransform(const float *input_data, float *trans_input, float *tmp_data, int start_index,
                           int real_cal_num, int out_w_block, ConvParameter *conv_param) {
  // input data format : nhwc
  int input_channel = conv_param->input_channel_;
  int input_width = conv_param->input_w_;
  int input_height = conv_param->input_h_;
  int pad_w = conv_param->pad_w_;
  int pad_h = conv_param->pad_h_;
  int ic4 = UP_DIV(input_channel, C4NUM);

  for (int cal_id = 0; cal_id < real_cal_num; cal_id++) {
    int x_id = start_index + cal_id;
    int origin_x = (x_id % out_w_block) * OUPUT_UNIT - pad_w;
    int origin_y = (x_id / out_w_block) * OUPUT_UNIT - pad_h;
    int real_x_start = origin_x > 0 ? 0 : -origin_x;
    int real_x_end = (origin_x + 4) < input_width ? 4 : (input_width - origin_x);
    int real_y_start = origin_y > 0 ? 0 : -origin_y;
    int real_y_end = (origin_y + 4) < input_height ? 4 : (input_height - origin_y);

    int src_plane_offset = input_channel * (origin_y * input_width + origin_x);
    int dst_plane_offset = cal_id * ic4 * C4NUM * 4 * 4;
    for (int ic = 0; ic < ic4; ic++) {
      // clear tmp buffer
      memset(tmp_data, 0, 4 * 4 * C4NUM * sizeof(float));

      // get real input block with padding
      int src_ic4_offset = src_plane_offset + ic * C4NUM;
      for (int interval = real_y_start; interval < real_y_end; interval++) {
        int src_y_offset = src_ic4_offset + interval * input_width * input_channel + real_x_start * input_channel;
        int dst_y_offset = interval * 4 * C4NUM + real_x_start * C4NUM;
        for (int j = 0; j < (real_x_end - real_x_start); j++) {
          int src_x_offset = src_y_offset + j * input_channel;
          int dst_x_offset = dst_y_offset + j * C4NUM;
          float *src_addr = (float *)input_data + src_x_offset;
          float *dst_addr = tmp_data + dst_x_offset;
          int remainder = (input_channel - ic * C4NUM) < C4NUM ? (input_channel - ic * C4NUM) : C4NUM;
          for (int k = 0; k < remainder; k++) {
            (dst_addr + k)[0] = (src_addr + k)[0];
          }
        }
      }
      // todo
      // input transform
      int dst_ic4_offset = dst_plane_offset + ic * 8 * C4NUM;
      size_t dst_step = ic4 * C4NUM * 8;
      float *trans_input_ptr = trans_input + dst_ic4_offset;
      Conv3x3InputUnit(tmp_data, trans_input_ptr, dst_step);
    }
  }
}

void Conv3x3FilterTransform(float *weight_data, float *trans_weight, int iC4, int output_channel, int kernel_plane) {
  int dst_step = iC4 * C4NUM * 4;
  for (int o = 0; o < output_channel; o++) {
    int oc4_block_num = o / C4NUM;
    int oc4_block_rem = o % C4NUM;
    int src_oc_offset = o * iC4 * C4NUM * kernel_plane;
    int dst_oc_offset = oc4_block_num * C4NUM * iC4 * C4NUM * 16 + oc4_block_rem;
    for (int i = 0; i < iC4; i++) {
      float *src_ic4_ptr = weight_data + src_oc_offset + i * kernel_plane * C4NUM;
      float *dst_ic4_ptr = trans_weight + dst_oc_offset + i * 4 * C4NUM;
#ifdef ENABLE_ARM
      float32x4_t g00 = vld1q_f32(src_ic4_ptr);
      float32x4_t g01 = vld1q_f32(src_ic4_ptr + 4);
      float32x4_t g02 = vld1q_f32(src_ic4_ptr + 2 * 4);
      float32x4_t g10 = vld1q_f32(src_ic4_ptr + 3 * 4);
      float32x4_t g11 = vld1q_f32(src_ic4_ptr + 4 * 4);
      float32x4_t g12 = vld1q_f32(src_ic4_ptr + 5 * 4);
      float32x4_t g20 = vld1q_f32(src_ic4_ptr + 6 * 4);
      float32x4_t g21 = vld1q_f32(src_ic4_ptr + 7 * 4);
      float32x4_t g22 = vld1q_f32(src_ic4_ptr + 8 * 4);
      float32x4_t two = vdupq_n_f32(2);

      float32x4_t dst00 = g00;
      float32x4_t dst01 = g01;
      float32x4_t dst02 = g02;

      float32x4_t dst10 = vaddq_f32(vmulq_n_f32(g00, 0.5), vmulq_n_f32(g10, 0.5));
      dst10 = vaddq_f32(dst10, vmulq_n_f32(g20, 0.5));
      float32x4_t dst11 = vaddq_f32(vmulq_n_f32(g01, 0.5), vmulq_n_f32(g11, 0.5));
      dst11 = vaddq_f32(dst11, vmulq_n_f32(g21, 0.5));
      float32x4_t dst12 = vaddq_f32(vmulq_n_f32(g02, 0.5), vmulq_n_f32(g12, 0.5));
      dst12 = vaddq_f32(dst12, vmulq_n_f32(g22, 0.5));

      float32x4_t dst20 = vsubq_f32(vmulq_n_f32(g00, 0.5), vmulq_n_f32(g10, 0.5));
      dst20 = vaddq_f32(dst20, vmulq_n_f32(g20, 0.5));
      float32x4_t dst21 = vsubq_f32(vmulq_n_f32(g01, 0.5), vmulq_n_f32(g11, 0.5));
      dst21 = vaddq_f32(dst21, vmulq_n_f32(g21, 0.5));
      float32x4_t dst22 = vsubq_f32(vmulq_n_f32(g02, 0.5), vmulq_n_f32(g12, 0.5));
      dst22 = vaddq_f32(dst22, vmulq_n_f32(g22, 0.5));

      float32x4_t dst30 = g20;
      float32x4_t dst31 = g21;
      float32x4_t dst32 = g22;

      float32x4_t m00 = dst00;
      float32x4_t m01 = vaddq_f32(vmulq_n_f32(dst00, 0.5), vmulq_n_f32(dst01, 0.5));
      m01 = vaddq_f32(m01, vmulq_n_f32(dst02, 0.5));
      float32x4_t m02 = vsubq_f32(vmulq_n_f32(dst00, 0.5), vmulq_n_f32(dst01, 0.5));
      m02 = vaddq_f32(m02, vmulq_n_f32(dst02, 0.5));
      float32x4_t m03 = dst02;

      float32x4_t m10 = dst10;
      float32x4_t m11 = vaddq_f32(vmulq_n_f32(dst10, 0.5), vmulq_n_f32(dst11, 0.5));
      m11 = vaddq_f32(m11, vmulq_n_f32(dst12, 0.5));
      float32x4_t m12 = vsubq_f32(vmulq_n_f32(dst10, 0.5), vmulq_n_f32(dst11, 0.5));
      m12 = vaddq_f32(m12, vmulq_n_f32(dst12, 0.5));
      float32x4_t m13 = dst12;

      float32x4_t m20 = dst20;
      float32x4_t m21 = vaddq_f32(vmulq_n_f32(dst20, 0.5), vmulq_n_f32(dst21, 0.5));
      m21 = vaddq_f32(m21, vmulq_n_f32(dst22, 0.5));
      float32x4_t m22 = vsubq_f32(vmulq_n_f32(dst20, 0.5), vmulq_n_f32(dst21, 0.5));
      m22 = vaddq_f32(m22, vmulq_n_f32(dst22, 0.5));
      float32x4_t m23 = dst22;

      float32x4_t m30 = dst30;
      float32x4_t m31 = vaddq_f32(vmulq_n_f32(dst30, 0.5), vmulq_n_f32(dst31, 0.5));
      m31 = vaddq_f32(m31, vmulq_n_f32(dst32, 0.5));
      float32x4_t m32 = vsubq_f32(vmulq_n_f32(dst30, 0.5), vmulq_n_f32(dst31, 0.5));
      m32 = vaddq_f32(m32, vmulq_n_f32(dst32, 0.5));
      float32x4_t m33 = dst32;

      dst_ic4_ptr[0] = m00[0];
      dst_ic4_ptr[4] = m00[1];
      dst_ic4_ptr[8] = m00[2];
      dst_ic4_ptr[12] = m00[3];

      dst_ic4_ptr[0 + dst_step] = m01[0];
      dst_ic4_ptr[4 + dst_step] = m01[1];
      dst_ic4_ptr[8 + dst_step] = m01[2];
      dst_ic4_ptr[12 + dst_step] = m01[3];

      dst_ic4_ptr[0 + 2 * dst_step] = m02[0];
      dst_ic4_ptr[4 + 2 * dst_step] = m02[1];
      dst_ic4_ptr[8 + 2 * dst_step] = m02[2];
      dst_ic4_ptr[12 + 2 * dst_step] = m02[3];

      dst_ic4_ptr[0 + 3 * dst_step] = m03[0];
      dst_ic4_ptr[4 + 3 * dst_step] = m03[1];
      dst_ic4_ptr[8 + 3 * dst_step] = m03[2];
      dst_ic4_ptr[12 + 3 * dst_step] = m03[3];

      dst_ic4_ptr[0 + 4 * dst_step] = m10[0];
      dst_ic4_ptr[4 + 4 * dst_step] = m10[1];
      dst_ic4_ptr[8 + 4 * dst_step] = m10[2];
      dst_ic4_ptr[12 + 4 * dst_step] = m10[3];

      dst_ic4_ptr[0 + 5 * dst_step] = m11[0];
      dst_ic4_ptr[4 + 5 * dst_step] = m11[1];
      dst_ic4_ptr[8 + 5 * dst_step] = m11[2];
      dst_ic4_ptr[12 + 5 * dst_step] = m11[3];

      dst_ic4_ptr[0 + 6 * dst_step] = m12[0];
      dst_ic4_ptr[4 + 6 * dst_step] = m12[1];
      dst_ic4_ptr[8 + 6 * dst_step] = m12[2];
      dst_ic4_ptr[12 + 6 * dst_step] = m12[3];

      dst_ic4_ptr[0 + 7 * dst_step] = m13[0];
      dst_ic4_ptr[4 + 7 * dst_step] = m13[1];
      dst_ic4_ptr[8 + 7 * dst_step] = m13[2];
      dst_ic4_ptr[12 + 7 * dst_step] = m13[3];

      dst_ic4_ptr[0 + 8 * dst_step] = m20[0];
      dst_ic4_ptr[4 + 8 * dst_step] = m20[1];
      dst_ic4_ptr[8 + 8 * dst_step] = m20[2];
      dst_ic4_ptr[12 + 8 * dst_step] = m20[3];

      dst_ic4_ptr[0 + 9 * dst_step] = m21[0];
      dst_ic4_ptr[4 + 9 * dst_step] = m21[1];
      dst_ic4_ptr[8 + 9 * dst_step] = m21[2];
      dst_ic4_ptr[12 + 9 * dst_step] = m21[3];

      dst_ic4_ptr[0 + 10 * dst_step] = m22[0];
      dst_ic4_ptr[4 + 10 * dst_step] = m22[1];
      dst_ic4_ptr[8 + 10 * dst_step] = m22[2];
      dst_ic4_ptr[12 + 10 * dst_step] = m22[3];

      dst_ic4_ptr[0 + 11 * dst_step] = m23[0];
      dst_ic4_ptr[4 + 11 * dst_step] = m23[1];
      dst_ic4_ptr[8 + 11 * dst_step] = m23[2];
      dst_ic4_ptr[12 + 11 * dst_step] = m23[3];

      dst_ic4_ptr[0 + 12 * dst_step] = m30[0];
      dst_ic4_ptr[4 + 12 * dst_step] = m30[1];
      dst_ic4_ptr[8 + 12 * dst_step] = m30[2];
      dst_ic4_ptr[12 + 12 * dst_step] = m30[3];

      dst_ic4_ptr[0 + 13 * dst_step] = m31[0];
      dst_ic4_ptr[4 + 13 * dst_step] = m31[1];
      dst_ic4_ptr[8 + 13 * dst_step] = m31[2];
      dst_ic4_ptr[12 + 13 * dst_step] = m31[3];

      dst_ic4_ptr[0 + 14 * dst_step] = m32[0];
      dst_ic4_ptr[4 + 14 * dst_step] = m32[1];
      dst_ic4_ptr[8 + 14 * dst_step] = m32[2];
      dst_ic4_ptr[12 + 14 * dst_step] = m32[3];

      dst_ic4_ptr[0 + 15 * dst_step] = m33[0];
      dst_ic4_ptr[4 + 15 * dst_step] = m33[1];
      dst_ic4_ptr[8 + 15 * dst_step] = m33[2];
      dst_ic4_ptr[12 + 15 * dst_step] = m33[3];
#else
      for (int j = 0; j < C4NUM; j++) {
        float *local_ptr = src_ic4_ptr + j;
        float dst00 = local_ptr[0];
        float dst01 = (local_ptr + 4)[0];
        float dst02 = (local_ptr + 8)[0];

        float dst10 = 0.5f * local_ptr[0] + 0.5f * (local_ptr + 12)[0] + 0.5f * (local_ptr + 24)[0];
        float dst11 = 0.5f * (local_ptr + 4)[0] + 0.5f * (local_ptr + 16)[0] + 0.5f * (local_ptr + 28)[0];
        float dst12 = 0.5f * (local_ptr + 8)[0] + 0.5f * (local_ptr + 20)[0] + 0.5f * (local_ptr + 32)[0];

        float dst20 = 0.5f * local_ptr[0] - 0.5f * (local_ptr + 12)[0] + 0.5f * (local_ptr + 24)[0];
        float dst21 = 0.5f * (local_ptr + 8)[0] - 0.5f * (local_ptr + 16)[0] + 0.5f * (local_ptr + 28)[0];
        float dst22 = 0.5f * (local_ptr + 8)[0] - 0.5f * (local_ptr + 20)[0] + 0.5f * (local_ptr + 32)[0];

        float dst30 = (local_ptr + 24)[0];
        float dst31 = (local_ptr + 28)[0];
        float dst32 = (local_ptr + 32)[0];

        float m00 = dst00;
        float m01 = 0.5f * dst00 + 0.5f * dst01 + 0.5f * dst02;
        float m02 = 0.5f * dst00 - 0.5f * dst01 + 0.5f * dst02;
        float m03 = dst02;

        float m10 = dst10;
        float m11 = 0.5f * dst10 + 0.5f * dst11 + 0.5f * dst12;
        float m12 = 0.5f * dst10 - 0.5f * dst11 + 0.5f * dst12;
        float m13 = dst12;

        float m20 = dst20;
        float m21 = 0.5f * dst20 + 0.5f * dst21 + 0.5f * dst22;
        float m22 = 0.5f * dst20 - 0.5f * dst21 + 0.5f * dst22;
        float m23 = dst22;

        float m30 = dst30;
        float m31 = 0.5f * dst30 + 0.5f * dst31 + 0.5f * dst32;
        float m32 = 0.5f * dst30 - 0.5f * dst31 + 0.5f * dst32;
        float m33 = dst32;

        *(dst_ic4_ptr + j * 4) = m00;
        *(dst_ic4_ptr + j * 4 + dst_step) = m01;
        *(dst_ic4_ptr + j * 4 + 2 * dst_step) = m02;
        *(dst_ic4_ptr + j * 4 + 3 * dst_step) = m03;

        *(dst_ic4_ptr + j * 4 + 4 * dst_step) = m10;
        *(dst_ic4_ptr + j * 4 + 5 * dst_step) = m11;
        *(dst_ic4_ptr + j * 4 + 6 * dst_step) = m12;
        *(dst_ic4_ptr + j * 4 + 7 * dst_step) = m13;

        *(dst_ic4_ptr + j * 4 + 8 * dst_step) = m20;
        *(dst_ic4_ptr + j * 4 + 9 * dst_step) = m21;
        *(dst_ic4_ptr + j * 4 + 10 * dst_step) = m22;
        *(dst_ic4_ptr + j * 4 + 11 * dst_step) = m23;

        *(dst_ic4_ptr + j * 4 + 12 * dst_step) = m30;
        *(dst_ic4_ptr + j * 4 + 13 * dst_step) = m31;
        *(dst_ic4_ptr + j * 4 + 14 * dst_step) = m32;
        *(dst_ic4_ptr + j * 4 + 15 * dst_step) = m33;
      }
#endif
    }
  }
}

void Conv3x3OutputUnit(const float *gemm_out, const float *bias_data, float *output_data, bool h_not_bound,
                       bool w_not_bound, int output_w, int real_num, ConvParameter *conv_param) {
  int new_output_channel = UP_DIV(conv_param->output_channel_, C4NUM) * C4NUM;
#ifdef ENABLE_ARM
  float32x4_t bias_ptr = vld1q_f32(bias_data);

  float32x4_t s00 = vld1q_f32(gemm_out);
  float32x4_t s01 = vld1q_f32(gemm_out + 4);
  float32x4_t s02 = vld1q_f32(gemm_out + 8);
  float32x4_t s03 = vld1q_f32(gemm_out + 12);

  float32x4_t s10 = vld1q_f32(gemm_out + 16);
  float32x4_t s11 = vld1q_f32(gemm_out + 20);
  float32x4_t s12 = vld1q_f32(gemm_out + 24);
  float32x4_t s13 = vld1q_f32(gemm_out + 28);

  float32x4_t s20 = vld1q_f32(gemm_out + 32);
  float32x4_t s21 = vld1q_f32(gemm_out + 36);
  float32x4_t s22 = vld1q_f32(gemm_out + 40);
  float32x4_t s23 = vld1q_f32(gemm_out + 44);

  float32x4_t s30 = vld1q_f32(gemm_out + 48);
  float32x4_t s31 = vld1q_f32(gemm_out + 52);
  float32x4_t s32 = vld1q_f32(gemm_out + 56);
  float32x4_t s33 = vld1q_f32(gemm_out + 60);

  float32x4_t t00 = vaddq_f32(s00, s10);
  t00 = vaddq_f32(t00, s20);

  float32x4_t t01 = vaddq_f32(s01, s11);
  t01 = vaddq_f32(t01, s21);

  float32x4_t t02 = vaddq_f32(s02, s12);
  t02 = vaddq_f32(t02, s22);

  float32x4_t t03 = vaddq_f32(s03, s13);
  t03 = vaddq_f32(t03, s23);

  float32x4_t t10 = vsubq_f32(s10, s20);
  t10 = vsubq_f32(t10, s30);

  float32x4_t t11 = vsubq_f32(s11, s21);
  t11 = vsubq_f32(t11, s31);

  float32x4_t t12 = vsubq_f32(s12, s22);
  t12 = vsubq_f32(t12, s32);

  float32x4_t t13 = vsubq_f32(s13, s23);
  t13 = vsubq_f32(t13, s33);

  float32x4_t d00 = vaddq_f32(t00, t01);
  d00 = vaddq_f32(d00, t02);
  d00 = vaddq_f32(d00, bias_ptr);

  float32x4_t d01 = vaddq_f32(t01, t02);
  d01 = vaddq_f32(d01, t03);
  d01 = vaddq_f32(d01, bias_ptr);

  float32x4_t d10 = vaddq_f32(t10, t11);
  d10 = vaddq_f32(d10, t12);
  d10 = vaddq_f32(d10, bias_ptr);

  float32x4_t d11 = vaddq_f32(t11, t12);
  d11 = vaddq_f32(d11, t13);
  d11 = vaddq_f32(d11, bias_ptr);

  (output_data)[0] = d00[0];
  (output_data + 1)[0] = d00[1];
  (output_data + 2)[0] = d00[2];
  (output_data + 3)[0] = d00[3];

  if (w_not_bound) {
    *(output_data + new_output_channel) = d01[0];
    *(output_data + new_output_channel + 1) = d01[1];
    *(output_data + new_output_channel + 2) = d01[2];
    *(output_data + new_output_channel + 3) = d01[3];
  }
  if (h_not_bound) {
    *(output_data + output_w * new_output_channel) = d10[0];
    *(output_data + output_w * new_output_channel + 1) = d10[1];
    *(output_data + output_w * new_output_channel + 2) = d10[2];
    *(output_data + output_w * new_output_channel + 3) = d10[3];
    if (w_not_bound) {
      *(output_data + output_w * new_output_channel + new_output_channel) = d11[0];
      *(output_data + output_w * new_output_channel + new_output_channel + 1) = d11[1];
      *(output_data + output_w * new_output_channel + new_output_channel + 2) = d11[2];
      *(output_data + output_w * new_output_channel + new_output_channel + 3) = d11[3];
    }
  }
#else
  for (int i = 0; i < C4NUM; i++) {
    const float *local_ptr = gemm_out + i;
    const float *bias_ptr = bias_data + i;

    float s00 = local_ptr[0];
    float s01 = (local_ptr + 4)[0];
    float s02 = (local_ptr + 8)[0];
    float s03 = (local_ptr + 12)[0];

    float s10 = (local_ptr + 16)[0];
    float s11 = (local_ptr + 20)[0];
    float s12 = (local_ptr + 24)[0];
    float s13 = (local_ptr + 28)[0];

    float s20 = (local_ptr + 32)[0];
    float s21 = (local_ptr + 36)[0];
    float s22 = (local_ptr + 40)[0];
    float s23 = (local_ptr + 44)[0];

    float s30 = (local_ptr + 48)[0];
    float s31 = (local_ptr + 52)[0];
    float s32 = (local_ptr + 56)[0];
    float s33 = (local_ptr + 60)[0];

    float t00 = s00 + s10 + s20;
    float t01 = s01 + s11 + s21;
    float t02 = s02 + s12 + s22;
    float t03 = s03 + s13 + s23;

    float t10 = s10 - s20 - s30;
    float t11 = s11 - s21 - s31;
    float t12 = s12 - s22 - s32;
    float t13 = s13 - s23 - s33;

    float d00 = t00 + t01 + t02 + bias_ptr[0];
    float d01 = t01 - t01 - t03 + bias_ptr[0];

    float d10 = t10 + t11 + t12 + bias_ptr[0];
    float d11 = t11 - t11 - t13 + bias_ptr[0];

    (output_data + i)[0] = d00;
    if (w_not_bound) {
      (output_data + i + new_output_channel)[0] = d01;
    }
    if (h_not_bound) {
      (output_data + i + output_w * new_output_channel)[0] = d10;
      if (w_not_bound) {
        (output_data + i + output_w * new_output_channel + new_output_channel)[0] = d11;
      }
    }
  }
#endif
}

void Conv3x3OutputTransform(const float *gemm_out, float *out_data, const float *bias_data, int start_index,
                            int real_cal_num, int out_w_block, ConvParameter *conv_param) {
  int output_channel = conv_param->output_channel_;
  int output_w = conv_param->output_w_;
  int output_h = conv_param->output_h_;
  int oc4 = UP_DIV(output_channel, C4NUM);

  for (int i = 0; i < real_cal_num; i++) {
    int out_w_index = (start_index + i) % out_w_block;
    int out_h_index = (start_index + i) / out_w_block;
    int src_tile_offset = i * oc4 * C4NUM * 16;
    int dst_tile_offset = output_channel * (out_w_index * OUPUT_UNIT + out_h_index * OUPUT_UNIT * output_w);

    for (int j = 0; j < oc4; j++) {
      int src_oc4_offset = src_tile_offset + j * 16 * C4NUM;
      int dst_oc4_offset = dst_tile_offset + j * C4NUM;
      const float *src_ptr = gemm_out + src_oc4_offset;
      const float *bias_ptr = bias_data + j * C4NUM;
      float *dst_ptr = out_data + dst_oc4_offset;

      // output transform
      int real_num = (output_channel - j * C4NUM) < C4NUM ? (output_channel - j * C4NUM) : C4NUM;
      bool w_not_bound = out_w_index * OUPUT_UNIT + 1 < output_w;
      bool h_not_bound = out_h_index * OUPUT_UNIT + 1 < output_h;
      Conv3x3OutputUnit(src_ptr, bias_ptr, dst_ptr, h_not_bound, w_not_bound, output_w, real_num, conv_param);
    }
  }
}

#ifdef ENABLE_FP16
// for fp16 convolution 3x3 filter/input/output transform
// F(4, 3)
void AssignTmpBuffer(int ic, int input_channel, int input_width, int real_x_start, int real_x_end,
                     int real_y_start, int real_y_end, int src_plane_offset, float16_t *tmp_data,
                     const float16_t *input_data) {
  // clear tmp buffer
  memset(tmp_data, 0, 36 * 8 * sizeof(float16_t));

  // get real input block with padding
  int src_ic8_offset = src_plane_offset + ic * C8NUM;
  for (int interval = real_y_start; interval < real_y_end; interval++) {
    int src_y_offset = src_ic8_offset + interval * input_width * input_channel + real_x_start * input_channel;
    int dst_y_offset = interval * 6 * C8NUM + real_x_start * C8NUM;
    for (int j = 0; j < (real_x_end - real_x_start); j++) {
      int src_x_offset = src_y_offset + j * input_channel;
      int dst_x_offset = dst_y_offset + j * C8NUM;
      float16_t *src_addr = (float16_t *)input_data + src_x_offset;
      float16_t *dst_addr = tmp_data + dst_x_offset;
      int remainder = (input_channel - ic * C8NUM) < C8NUM ? (input_channel - ic * C8NUM) : C8NUM;
      for (int k = 0; k < remainder; k++) {
        (dst_addr + k)[0] = (src_addr + k)[0];
      }
    }
  }
}

void Conv3x3InputUnit(float16_t *tmp_data, float16_t *trans_input_data, size_t step) {
  // matrix BT
  // [4, 0, -5, 0, 1, 0
  // 0, -4, -4, 1, 1, 0
  // 0, 4, -4, -1, 1, 0
  // 0, -2, -1, 2, 1, 0
  // 0, 2, -1, -2, 1, 0
  // 0, 4, 0, -5, 0, 1]

#ifdef ENABLE_ARM
  float16x8_t d00 = vld1q_f16(tmp_data);
  float16x8_t d01 = vld1q_f16(tmp_data + 8);
  float16x8_t d02 = vld1q_f16(tmp_data + 2 * 8);
  float16x8_t d03 = vld1q_f16(tmp_data + 3 * 8);
  float16x8_t d04 = vld1q_f16(tmp_data + 4 * 8);
  float16x8_t d05 = vld1q_f16(tmp_data + 5 * 8);

  float16x8_t d10 = vld1q_f16(tmp_data + 6 * 8);
  float16x8_t d11 = vld1q_f16(tmp_data + 7 * 8);
  float16x8_t d12 = vld1q_f16(tmp_data + 8 * 8);
  float16x8_t d13 = vld1q_f16(tmp_data + 9 * 8);
  float16x8_t d14 = vld1q_f16(tmp_data + 10 * 8);
  float16x8_t d15 = vld1q_f16(tmp_data + 11 * 8);

  float16x8_t d20 = vld1q_f16(tmp_data + 12 * 8);
  float16x8_t d21 = vld1q_f16(tmp_data + 13 * 8);
  float16x8_t d22 = vld1q_f16(tmp_data + 14 * 8);
  float16x8_t d23 = vld1q_f16(tmp_data + 15 * 8);
  float16x8_t d24 = vld1q_f16(tmp_data + 16 * 8);
  float16x8_t d25 = vld1q_f16(tmp_data + 17 * 8);

  float16x8_t d30 = vld1q_f16(tmp_data + 18 * 8);
  float16x8_t d31 = vld1q_f16(tmp_data + 19 * 8);
  float16x8_t d32 = vld1q_f16(tmp_data + 20 * 8);
  float16x8_t d33 = vld1q_f16(tmp_data + 21 * 8);
  float16x8_t d34 = vld1q_f16(tmp_data + 22 * 8);
  float16x8_t d35 = vld1q_f16(tmp_data + 23 * 8);

  float16x8_t d40 = vld1q_f16(tmp_data + 24 * 8);
  float16x8_t d41 = vld1q_f16(tmp_data + 25 * 8);
  float16x8_t d42 = vld1q_f16(tmp_data + 26 * 8);
  float16x8_t d43 = vld1q_f16(tmp_data + 27 * 8);
  float16x8_t d44 = vld1q_f16(tmp_data + 28 * 8);
  float16x8_t d45 = vld1q_f16(tmp_data + 29 * 8);

  float16x8_t d50 = vld1q_f16(tmp_data + 30 * 8);
  float16x8_t d51 = vld1q_f16(tmp_data + 31 * 8);
  float16x8_t d52 = vld1q_f16(tmp_data + 32 * 8);
  float16x8_t d53 = vld1q_f16(tmp_data + 33 * 8);
  float16x8_t d54 = vld1q_f16(tmp_data + 34 * 8);
  float16x8_t d55 = vld1q_f16(tmp_data + 35 * 8);

  float16x8_t t00 = vaddq_f16(vsubq_f16(vmulq_n_f16(d00, 4), vmulq_n_f16(d20, 5)), d40);
  float16x8_t t01 = vaddq_f16(vsubq_f16(vmulq_n_f16(d01, 4), vmulq_n_f16(d21, 5)), d41);
  float16x8_t t02 = vaddq_f16(vsubq_f16(vmulq_n_f16(d02, 4), vmulq_n_f16(d22, 5)), d42);
  float16x8_t t03 = vaddq_f16(vsubq_f16(vmulq_n_f16(d03, 4), vmulq_n_f16(d23, 5)), d43);
  float16x8_t t04 = vaddq_f16(vsubq_f16(vmulq_n_f16(d04, 4), vmulq_n_f16(d24, 5)), d44);
  float16x8_t t05 = vaddq_f16(vsubq_f16(vmulq_n_f16(d05, 4), vmulq_n_f16(d25, 5)), d45);

  float16x8_t t10 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(d10, d20), -4), d30), d40);
  float16x8_t t11 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(d11, d21), -4), d31), d41);
  float16x8_t t12 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(d12, d22), -4), d32), d42);
  float16x8_t t13 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(d13, d23), -4), d33), d43);
  float16x8_t t14 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(d14, d24), -4), d34), d44);
  float16x8_t t15 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(d15, d25), -4), d35), d45);

  float16x8_t t20 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d10, d20), 4), d30), d40);
  float16x8_t t21 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d11, d21), 4), d31), d41);
  float16x8_t t22 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d12, d22), 4), d32), d42);
  float16x8_t t23 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d13, d23), 4), d33), d43);
  float16x8_t t24 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d14, d24), 4), d34), d44);
  float16x8_t t25 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d15, d25), 4), d35), d45);

  float16x8_t t30 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d30, d10), 2), d20), d40);
  float16x8_t t31 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d31, d11), 2), d21), d41);
  float16x8_t t32 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d32, d12), 2), d22), d42);
  float16x8_t t33 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d33, d13), 2), d23), d43);
  float16x8_t t34 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d34, d14), 2), d24), d44);
  float16x8_t t35 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d35, d15), 2), d25), d45);

  float16x8_t t40 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d10, d30), 2), d20), d40);
  float16x8_t t41 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d11, d31), 2), d21), d41);
  float16x8_t t42 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d12, d32), 2), d22), d42);
  float16x8_t t43 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d13, d33), 2), d23), d43);
  float16x8_t t44 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d14, d34), 2), d24), d44);
  float16x8_t t45 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(d15, d35), 2), d25), d45);

  float16x8_t t50 = vaddq_f16(vaddq_f16(vmulq_n_f16(d10, 4), vmulq_n_f16(d30, -5)), d50);
  float16x8_t t51 = vaddq_f16(vaddq_f16(vmulq_n_f16(d11, 4), vmulq_n_f16(d31, -5)), d51);
  float16x8_t t52 = vaddq_f16(vaddq_f16(vmulq_n_f16(d12, 4), vmulq_n_f16(d32, -5)), d52);
  float16x8_t t53 = vaddq_f16(vaddq_f16(vmulq_n_f16(d13, 4), vmulq_n_f16(d33, -5)), d53);
  float16x8_t t54 = vaddq_f16(vaddq_f16(vmulq_n_f16(d14, 4), vmulq_n_f16(d34, -5)), d54);
  float16x8_t t55 = vaddq_f16(vaddq_f16(vmulq_n_f16(d15, 4), vmulq_n_f16(d35, -5)), d55);

  float16x8_t m00 = vaddq_f16(vsubq_f16(vmulq_n_f16(t00, 4), vmulq_n_f16(t02, 5)), t04);
  float16x8_t m01 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(t01, t02), -4), t03), t04);
  float16x8_t m02 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t01, t02), 4), t03), t04);
  float16x8_t m03 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t03, t01), 2), t02), t04);
  float16x8_t m04 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t01, t03), 2), t02), t04);
  float16x8_t m05 = vaddq_f16(vaddq_f16(vmulq_n_f16(t01, 4), vmulq_n_f16(t03, -5)), t05);

  float16x8_t m10 = vaddq_f16(vsubq_f16(vmulq_n_f16(t10, 4), vmulq_n_f16(t12, 5)), t14);
  float16x8_t m11 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(t11, t12), -4), t13), t14);
  float16x8_t m12 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t11, t12), 4), t13), t14);
  float16x8_t m13 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t13, t11), 2), t12), t14);
  float16x8_t m14 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t11, t13), 2), t12), t14);
  float16x8_t m15 = vaddq_f16(vaddq_f16(vmulq_n_f16(t11, 4), vmulq_n_f16(t13, -5)), t15);

  float16x8_t m20 = vaddq_f16(vsubq_f16(vmulq_n_f16(t20, 4), vmulq_n_f16(t22, 5)), t24);
  float16x8_t m21 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(t21, t22), -4), t23), t24);
  float16x8_t m22 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t21, t22), 4), t23), t24);
  float16x8_t m23 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t23, t21), 2), t22), t24);
  float16x8_t m24 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t21, t23), 2), t22), t24);
  float16x8_t m25 = vaddq_f16(vaddq_f16(vmulq_n_f16(t21, 4), vmulq_n_f16(t23, -5)), t25);

  float16x8_t m30 = vaddq_f16(vsubq_f16(vmulq_n_f16(t30, 4), vmulq_n_f16(t32, 5)), t34);
  float16x8_t m31 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(t31, t32), -4), t33), t34);
  float16x8_t m32 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t31, t32), 4), t33), t34);
  float16x8_t m33 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t33, t31), 2), t32), t34);
  float16x8_t m34 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t31, t33), 2), t32), t34);
  float16x8_t m35 = vaddq_f16(vaddq_f16(vmulq_n_f16(t31, 4), vmulq_n_f16(t33, -5)), t35);

  float16x8_t m40 = vaddq_f16(vsubq_f16(vmulq_n_f16(t40, 4), vmulq_n_f16(t42, 5)), t44);
  float16x8_t m41 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(t41, t42), -4), t43), t44);
  float16x8_t m42 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t41, t42), 4), t43), t44);
  float16x8_t m43 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t43, t41), 2), t42), t44);
  float16x8_t m44 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t41, t43), 2), t42), t44);
  float16x8_t m45 = vaddq_f16(vaddq_f16(vmulq_n_f16(t41, 4), vmulq_n_f16(t43, -5)), t45);

  float16x8_t m50 = vaddq_f16(vsubq_f16(vmulq_n_f16(t50, 4), vmulq_n_f16(t52, 5)), t54);
  float16x8_t m51 = vaddq_f16(vaddq_f16(vmulq_n_f16(vaddq_f16(t51, t52), -4), t53), t54);
  float16x8_t m52 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t51, t52), 4), t53), t54);
  float16x8_t m53 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t53, t51), 2), t52), t54);
  float16x8_t m54 = vaddq_f16(vsubq_f16(vmulq_n_f16(vsubq_f16(t51, t53), 2), t52), t54);
  float16x8_t m55 = vaddq_f16(vaddq_f16(vmulq_n_f16(t51, 4), vmulq_n_f16(t53, -5)), t55);

  vst1q_f16(trans_input_data, m00);
  vst1q_f16(trans_input_data + step, m01);
  vst1q_f16(trans_input_data + 2 * step, m02);
  vst1q_f16(trans_input_data + 3 * step, m03);
  vst1q_f16(trans_input_data + 4 * step, m04);
  vst1q_f16(trans_input_data + 5 * step, m05);

  vst1q_f16(trans_input_data + 6 * step, m10);
  vst1q_f16(trans_input_data + 7 * step, m11);
  vst1q_f16(trans_input_data + 8 * step, m12);
  vst1q_f16(trans_input_data + 9 * step, m13);
  vst1q_f16(trans_input_data + 10 * step, m14);
  vst1q_f16(trans_input_data + 11 * step, m15);

  vst1q_f16(trans_input_data + 12 * step, m20);
  vst1q_f16(trans_input_data + 13 * step, m21);
  vst1q_f16(trans_input_data + 14 * step, m22);
  vst1q_f16(trans_input_data + 15 * step, m23);
  vst1q_f16(trans_input_data + 16 * step, m24);
  vst1q_f16(trans_input_data + 17 * step, m25);

  vst1q_f16(trans_input_data + 18 * step, m30);
  vst1q_f16(trans_input_data + 19 * step, m31);
  vst1q_f16(trans_input_data + 20 * step, m32);
  vst1q_f16(trans_input_data + 21 * step, m33);
  vst1q_f16(trans_input_data + 22 * step, m34);
  vst1q_f16(trans_input_data + 23 * step, m35);

  vst1q_f16(trans_input_data + 24 * step, m40);
  vst1q_f16(trans_input_data + 25 * step, m41);
  vst1q_f16(trans_input_data + 26 * step, m42);
  vst1q_f16(trans_input_data + 27 * step, m43);
  vst1q_f16(trans_input_data + 28 * step, m44);
  vst1q_f16(trans_input_data + 29 * step, m45);

  vst1q_f16(trans_input_data + 30 * step, m50);
  vst1q_f16(trans_input_data + 31 * step, m51);
  vst1q_f16(trans_input_data + 32 * step, m52);
  vst1q_f16(trans_input_data + 33 * step, m53);
  vst1q_f16(trans_input_data + 34 * step, m54);
  vst1q_f16(trans_input_data + 35 * step, m55);
#else
  for (int i = 0; i < C8NUM; i++) {
    float16_t *local_ptr = tmp_data + i;
    float16_t d00 = local_ptr[0];
    float16_t d01 = (local_ptr + C8NUM)[0];
    float16_t d02 = (local_ptr + 2 * C8NUM)[0];
    float16_t d03 = (local_ptr + 3 * C8NUM)[0];
    float16_t d04 = (local_ptr + 4 * C8NUM)[0];
    float16_t d05 = (local_ptr + 5 * C8NUM)[0];

    float16_t d10 = (local_ptr + 6 * C8NUM)[0];
    float16_t d11 = (local_ptr + 7 * C8NUM)[0];
    float16_t d12 = (local_ptr + 8 * C8NUM)[0];
    float16_t d13 = (local_ptr + 9 * C8NUM)[0];
    float16_t d14 = (local_ptr + 10 * C8NUM)[0];
    float16_t d15 = (local_ptr + 11 * C8NUM)[0];

    float16_t d20 = (local_ptr + 12 * C8NUM)[0];
    float16_t d21 = (local_ptr + 13 * C8NUM)[0];
    float16_t d22 = (local_ptr + 14 * C8NUM)[0];
    float16_t d23 = (local_ptr + 15 * C8NUM)[0];
    float16_t d24 = (local_ptr + 16 * C8NUM)[0];
    float16_t d25 = (local_ptr + 17 * C8NUM)[0];

    float16_t d30 = (local_ptr + 18 * C8NUM)[0];
    float16_t d31 = (local_ptr + 19 * C8NUM)[0];
    float16_t d32 = (local_ptr + 20 * C8NUM)[0];
    float16_t d33 = (local_ptr + 21 * C8NUM)[0];
    float16_t d34 = (local_ptr + 22 * C8NUM)[0];
    float16_t d35 = (local_ptr + 23 * C8NUM)[0];

    float16_t d40 = (local_ptr + 24 * C8NUM)[0];
    float16_t d41 = (local_ptr + 25 * C8NUM)[0];
    float16_t d42 = (local_ptr + 26 * C8NUM)[0];
    float16_t d43 = (local_ptr + 27 * C8NUM)[0];
    float16_t d44 = (local_ptr + 28 * C8NUM)[0];
    float16_t d45 = (local_ptr + 29 * C8NUM)[0];

    float16_t d50 = (local_ptr + 30 * C8NUM)[0];
    float16_t d51 = (local_ptr + 31 * C8NUM)[0];
    float16_t d52 = (local_ptr + 32 * C8NUM)[0];
    float16_t d53 = (local_ptr + 33 * C8NUM)[0];
    float16_t d54 = (local_ptr + 34 * C8NUM)[0];
    float16_t d55 = (local_ptr + 35 * C8NUM)[0];

    float16_t t00 = d00 * 4 - d20 * 5 + d40;
    float16_t t01 = d01 * 4 - d21 * 5 + d41;
    float16_t t02 = d02 * 4 - d22 * 5 + d42;
    float16_t t03 = d03 * 4 - d23 * 5 + d43;
    float16_t t04 = d04 * 4 - d24 * 5 + d44;
    float16_t t05 = d05 * 4 - d25 * 5 + d45;

    float16_t t10 = (d10 + d20) * -4 + d30 + d40;
    float16_t t11 = (d11 + d21) * -4 + d31 + d41;
    float16_t t12 = (d12 + d22) * -4 + d32 + d42;
    float16_t t13 = (d13 + d23) * -4 + d33 + d43;
    float16_t t14 = (d14 + d24) * -4 + d34 + d44;
    float16_t t15 = (d15 + d25) * -4 + d35 + d45;

    float16_t t20 = (d10 - d20) * 4 - d30 + d40;
    float16_t t21 = (d11 - d21) * 4 - d31 + d41;
    float16_t t22 = (d12 - d22) * 4 - d32 + d42;
    float16_t t23 = (d13 - d23) * 4 - d33 + d43;
    float16_t t24 = (d14 - d24) * 4 - d34 + d44;
    float16_t t25 = (d15 - d25) * 4 - d35 + d45;

    float16_t t30 = (d30 - d10) * 2 - d20 + d40;
    float16_t t31 = (d31 - d11) * 2 - d21 + d41;
    float16_t t32 = (d32 - d12) * 2 - d22 + d42;
    float16_t t33 = (d33 - d13) * 2 - d23 + d43;
    float16_t t34 = (d34 - d14) * 2 - d24 + d44;
    float16_t t35 = (d35 - d15) * 2 - d25 + d45;

    float16_t t40 = (d10 - d30) * 2 - d20 + d40;
    float16_t t41 = (d11 - d31) * 2 - d21 + d41;
    float16_t t42 = (d12 - d32) * 2 - d22 + d42;
    float16_t t43 = (d13 - d33) * 2 - d23 + d43;
    float16_t t44 = (d14 - d34) * 2 - d24 + d44;
    float16_t t45 = (d15 - d35) * 2 - d25 + d45;

    float16_t t50 = d10 * 4 - d30 * 5 + d50;
    float16_t t51 = d11 * 4 - d31 * 5 + d51;
    float16_t t52 = d12 * 4 - d32 * 5 + d52;
    float16_t t53 = d13 * 4 - d33 * 5 + d53;
    float16_t t54 = d14 * 4 - d34 * 5 + d54;
    float16_t t55 = d15 * 4 - d35 * 5 + d55;

    float16_t m00 = 4 * t00 - 5 * t02 + t04;
    float16_t m01 = (t01 + t02) * -4 + t03 + t04;
    float16_t m02 = (t01 - t02) * 4 - t03 + t04;
    float16_t m03 = (t03 - t01) * 2 - t02 + t04;
    float16_t m04 = (t01 - t03) * 2 - t02 + t04;
    float16_t m05 = 4 * t01 - 5 * t03 + t05;

    float16_t m10 = 4 * t10 - 5 * t12 + t14;
    float16_t m11 = (t11 + t12) * -4 + t13 + t14;
    float16_t m12 = (t11 - t12) * 4 - t13 + t14;
    float16_t m13 = (t13 - t11) * 2 - t12 + t14;
    float16_t m14 = (t11 - t13) * 2 - t12 + t14;
    float16_t m15 = 4 * t11 - 5 * t13 + t15;

    float16_t m20 = 4 * t20 - 5 * t22 + t24;
    float16_t m21 = (t21 + t22) * -4 + t23 + t24;
    float16_t m22 = (t21 - t22) * 4 - t23 + t24;
    float16_t m23 = (t23 - t21) * 2 - t22 + t24;
    float16_t m24 = (t21 - t23) * 2 - t22 + t24;
    float16_t m25 = 4 * t21 - 5 * t23 + t25;

    float16_t m30 = 4 * t30 - 5 * t32 + t34;
    float16_t m31 = (t31 + t32) * -4 + t33 + t34;
    float16_t m32 = (t31 - t32) * 4 - t33 + t34;
    float16_t m33 = (t33 - t31) * 2 - t32 + t34;
    float16_t m34 = (t31 - t33) * 2 - t32 + t34;
    float16_t m35 = 4 * t31 - 5 * t33 + t35;

    float16_t m40 = 4 * t40 - 5 * t42 + t44;
    float16_t m41 = (t41 + t42) * -4 + t43 + t44;
    float16_t m42 = (t41 - t42) * 4 - t43 + t44;
    float16_t m43 = (t43 - t41) * 2 - t42 + t44;
    float16_t m44 = (t41 - t43) * 2 - t42 + t44;
    float16_t m45 = 4 * t41 - 5 * t43 + t45;

    float16_t m50 = 4 * t50 - 5 * t52 + t54;
    float16_t m51 = (t51 + t52) * -4 + t53 + t54;
    float16_t m52 = (t51 - t52) * 4 - t53 + t54;
    float16_t m53 = (t53 - t51) * 2 - t52 + t54;
    float16_t m54 = (t51 - t53) * 2 - t52 + t54;
    float16_t m55 = 4 * t51 - 5 * t53 + t55;

    (trans_input_data + i)[0] = m00;
    (trans_input_data + i + step)[0] = m01;
    (trans_input_data + i + 2 * step)[0] = m02;
    (trans_input_data + i + 3 * step)[0] = m03;
    (trans_input_data + i + 4 * step)[0] = m04;
    (trans_input_data + i + 5 * step)[0] = m05;

    (trans_input_data + i + 6 * step)[0] = m10;
    (trans_input_data + i + 7 * step)[0] = m11;
    (trans_input_data + i + 8 * step)[0] = m12;
    (trans_input_data + i + 9 * step)[0] = m13;
    (trans_input_data + i + 10 * step)[0] = m14;
    (trans_input_data + i + 11 * step)[0] = m15;

    (trans_input_data + i + 12 * step)[0] = m20;
    (trans_input_data + i + 13 * step)[0] = m21;
    (trans_input_data + i + 14 * step)[0] = m22;
    (trans_input_data + i + 15 * step)[0] = m23;
    (trans_input_data + i + 16 * step)[0] = m24;
    (trans_input_data + i + 17 * step)[0] = m25;

    (trans_input_data + i + 18 * step)[0] = m30;
    (trans_input_data + i + 19 * step)[0] = m31;
    (trans_input_data + i + 20 * step)[0] = m32;
    (trans_input_data + i + 21 * step)[0] = m33;
    (trans_input_data + i + 22 * step)[0] = m34;
    (trans_input_data + i + 23 * step)[0] = m35;

    (trans_input_data + i + 24 * step)[0] = m40;
    (trans_input_data + i + 25 * step)[0] = m41;
    (trans_input_data + i + 26 * step)[0] = m42;
    (trans_input_data + i + 27 * step)[0] = m43;
    (trans_input_data + i + 28 * step)[0] = m44;
    (trans_input_data + i + 29 * step)[0] = m45;

    (trans_input_data + i + 30 * step)[0] = m50;
    (trans_input_data + i + 31 * step)[0] = m51;
    (trans_input_data + i + 32 * step)[0] = m52;
    (trans_input_data + i + 33 * step)[0] = m53;
    (trans_input_data + i + 34 * step)[0] = m54;
    (trans_input_data + i + 35 * step)[0] = m55;
  }
#endif
}

void Conv3x3InputTransform(const float16_t *input_data, float16_t *trans_input, float16_t *tmp_data, int start_index,
                           int real_cal_num, int out_w_block, ConvParameter *conv_param) {
   // input data format : nhwc
  int input_channel = conv_param->input_channel_;
  int input_width = conv_param->input_w_;
  int input_height = conv_param->input_h_;
  int pad_w = conv_param->pad_w_;
  int pad_h = conv_param->pad_h_;
  int ic8 = UP_DIV(input_channel, C8NUM);

  for (int cal_id = 0; cal_id < real_cal_num; cal_id++) {
    int x_id = start_index + cal_id;
    int origin_x = (x_id % out_w_block) * 6 - pad_w;
    int origin_y = (x_id / out_w_block) * 6 - pad_h;
    int real_x_start = origin_x > 0 ? 0 : -origin_x;
    int real_x_end = (origin_x + 6) < input_width ? 6 : (input_width - origin_x);
    int real_y_start = origin_y > 0 ? 0 : -origin_y;
    int real_y_end = (origin_y + 6) < input_height ? 6 : (input_height - origin_y);

    int src_plane_offset = input_channel * (origin_y * input_width + origin_x);
    int dst_plane_offset = cal_id * C8NUM;
    for (int ic = 0; ic < ic8; ic++) {
      // copy data from origin input to tmp buffer
      AssignTmpBuffer(ic, input_channel, input_width, real_x_start, real_x_end, real_y_start, real_y_end,
                      src_plane_offset, tmp_data, input_data);

      // input transform
      int dst_ic8_offset = dst_plane_offset + ic * 8 * C8NUM;
      size_t dst_step = ic8 * C8NUM * 36;
      float16_t *trans_input_ptr = trans_input + dst_ic8_offset;
      Conv3x3InputUnit(tmp_data, trans_input_ptr, dst_step, input_zp);
    }
  }
}

void Conv3x3FilterTransform(const float16_t *weight_data, float16_t *trans_weight, int iC8, int output_channel,
                            int kernel_plane) {
  // matrix G                       matrix GT
  //[ 1/4,     0,     0            [1/4, -1/6, -1/6, 1/24,  1/24, 0
  //  -1/6,  -1/6,  -1/6               0, -1/6,  1/6, 1/12, -1/12, 0
  //  -1/6,   1/6,  -1/6               0, -1/6, -1/6,  1/6,   1/6, 1]
  //  1/24,  1/12,   1/6
  //  1/24, -1/12,   1/6
  //     0,     0,     1]

  int dst_step = iC8 * C8NUM * 8;
  for (int o = 0; o < output_channel; o++) {
    int oc8_block_num = o / C8NUM;
    int oc8_block_rem = o % C8NUM;
    int src_oc_offset = o * iC8 * C8NUM * kernel_plane;
    int dst_oc_offset = oc8_block_num * C4NUM * iC8 * C8NUM * 36 + oc8_block_rem;
    for (int i = 0; i < iC8; i++) {
      auto src_ic8_ptr = weight_data + src_oc_offset + i * kernel_plane * C8NUM;
      auto dst_ic8_ptr = trans_weight + dst_oc_offset + i * 6 * C8NUM;
#ifdef ENABLE_ARM
      float16x8_t g00 = vld1q_f16(src_ic8_ptr);
      float16x8_t g01 = vld1q_f16(src_ic8_ptr + 8);
      float16x8_t g02 = vld1q_f16(src_ic8_ptr + 2 * 8);
      float16x8_t g10 = vld1q_f16(src_ic8_ptr + 3 * 8);
      float16x8_t g11 = vld1q_f16(src_ic8_ptr + 4 * 8);
      float16x8_t g12 = vld1q_f16(src_ic8_ptr + 5 * 8);
      float16x8_t g20 = vld1q_f16(src_ic8_ptr + 6 * 8);
      float16x8_t g21 = vld1q_f16(src_ic8_ptr + 7 * 8);
      float16x8_t g22 = vld1q_f16(src_ic8_ptr + 8 * 8);

      float16x8_t dst00 = vmulq_n_f16(g00, 0.25);
      float16x8_t dst01 = vmulq_n_f16(g01, 0.25);
      float16x8_t dst02 = vmulq_n_f16(g02, 0.25);

      float16x8_t dst10 = vmulq_n_f16(vaddq_f16(vaddq_f16(g00, g10), g20), -0.1666666666666667);
      float16x8_t dst11 = vmulq_n_f16(vaddq_f16(vaddq_f16(g01, g11), g21), -0.1666666666666667);
      float16x8_t dst12 = vmulq_n_f16(vaddq_f16(vaddq_f16(g02, g12), g22), -0.1666666666666667);

      float16x8_t dst20 = vmulq_n_f16(vaddq_f16(vsubq_f16(g00, g10), g20), -0.1666666666666667);
      float16x8_t dst21 = vmulq_n_f16(vaddq_f16(vsubq_f16(g01, g11), g21), -0.1666666666666667);
      float16x8_t dst22 = vmulq_n_f16(vaddq_f16(vsubq_f16(g02, g12), g22), -0.1666666666666667);

      float16x8_t dst30 =
        vaddq_f16((vaddq_f16(vmulq_n_f16(g00, 0.041666666666667), vmulq_n_f16(g01, 0.083333333333333))),
                  vmulq_n_f16(g02, 0.1666666666666667));
      float16x8_t dst31 =
        vaddq_f16((vaddq_f16(vmulq_n_f16(g10, 0.041666666666667), vmulq_n_f16(g11, 0.083333333333333))),
                  vmulq_n_f16(g12, 0.1666666666666667));
      float16x8_t dst32 =
        vaddq_f16((vaddq_f16(vmulq_n_f16(g20, 0.041666666666667), vmulq_n_f16(g21, 0.083333333333333))),
                  vmulq_n_f16(g22, 0.1666666666666667));

      float16x8_t dst40 =
        vaddq_f16((vsubq_f16(vmulq_n_f16(g00, 0.041666666666667), vmulq_n_f16(g01, 0.083333333333333))),
                  vmulq_n_f16(g02, 0.1666666666666667));
      float16x8_t dst41 =
        vaddq_f16((vsubq_f16(vmulq_n_f16(g10, 0.041666666666667), vmulq_n_f16(g11, 0.083333333333333))),
                  vmulq_n_f16(g12, 0.1666666666666667));
      float16x8_t dst42 =
        vaddq_f16((vsubq_f16(vmulq_n_f16(g20, 0.041666666666667), vmulq_n_f16(g21, 0.083333333333333))),
                  vmulq_n_f16(g22, 0.1666666666666667));

      float16x8_t dst50 = g20;
      float16x8_t dst51 = g21;
      float16x8_t dst52 = g22;

      float16x8_t m00 = vmulq_n_f16(dst00, 0.25);
      float16x8_t m01 = vmulq_n_f16(vaddq_f16(vaddq_f16(dst00, dst01), dst02), -0.1666666666666667);
      float16x8_t m02 = vmulq_n_f16(vaddq_f16(vsubq_f16(dst00, dst01), dst02), -0.1666666666666667);
      float16x8_t m03 =
        vaddq_f16(vaddq_f16(vmulq_n_f16(dst00, 0.041666666666667), vmulq_n_f16(dst01, 0.083333333333333)),
                  vmulq_n_f16(dst02, 0.1666666666666667));
      float16x8_t m04 =
        vaddq_f16(vsubq_f16(vmulq_n_f16(dst00, 0.041666666666667), vmulq_n_f16(dst01, 0.083333333333333)),
                  vmulq_n_f16(dst02, 0.1666666666666667));
      float16x8_t m05 = dst02;

      float16x8_t m10 = vmulq_n_s16(dst10, 0.25);
      float16x8_t m11 = vmulq_n_f16(vaddq_f16(vaddq_f16(dst10, dst11), dst12), -0.1666666666666667);
      float16x8_t m12 = vmulq_n_f16(vaddq_f16(vsubq_f16(dst10, dst11), dst12), -0.1666666666666667);
      float16x8_t m13 =
        vaddq_f16(vaddq_f16(vmulq_n_f16(dst10, 0.041666666666667), vmulq_n_f16(dst11, 0.083333333333333)),
                  vmulq_n_f16(dst12, 0.1666666666666667));
      float16x8_t m14 =
        vaddq_f16(vsubq_f16(vmulq_n_f16(dst10, 0.041666666666667), vmulq_n_f16(dst11, 0.083333333333333)),
                  vmulq_n_f16(dst12, 0.1666666666666667));
      float16x8_t m15 = dst12;

      float16x8_t m20 = vmulq_n_s16(dst20, 0.25);
      float16x8_t m21 = vmulq_n_f16(vaddq_f16(vaddq_f16(dst20, dst21), dst22), -0.1666666666666667);
      float16x8_t m22 = vmulq_n_f16(vaddq_f16(vsubq_f16(dst20, dst21), dst22), -0.1666666666666667);
      float16x8_t m23 = m13 =
        vaddq_f16(vaddq_f16(vmulq_n_f16(dst20, 0.041666666666667), vmulq_n_f16(dst21, 0.083333333333333)),
                  vmulq_n_f16(dst22, 0.1666666666666667));
      float16x8_t m24 =
        vaddq_f16(vsubq_f16(vmulq_n_f16(dst20, 0.041666666666667), vmulq_n_f16(dst21, 0.083333333333333)),
                  vmulq_n_f16(dst22, 0.1666666666666667));
      float16x8_t m25 = dst22;

      float16x8_t m30 = vmulq_n_s16(dst30, 0.25);
      float16x8_t m31 = vmulq_n_f16(vaddq_f16(vaddq_f16(dst30, dst31), dst32), -0.1666666666666667);
      float16x8_t m32 = vmulq_n_f16(vaddq_f16(vsubq_f16(dst30, dst31), dst32), -0.1666666666666667);
      float16x8_t m33 =
        vaddq_f16(vaddq_f16(vmulq_n_f16(dst30, 0.041666666666667), vmulq_n_f16(dst31, 0.083333333333333)),
                  vmulq_n_f16(dst32, 0.1666666666666667));
      float16x8_t m34 =
        vaddq_f16(vsubq_f16(vmulq_n_f16(dst30, 0.041666666666667), vmulq_n_f16(dst31, 0.083333333333333)),
                  vmulq_n_f16(dst32, 0.1666666666666667));
      float16x8_t m35 = dst32;

      float16x8_t m40 = vmulq_n_f16(dst40, 0.25);
      float16x8_t m41 = vmulq_n_f16(vaddq_f16(vaddq_f16(dst40, dst41), dst42), -0.1666666666666667);
      float16x8_t m42 = vmulq_n_f16(vaddq_f16(vsubq_f16(dst40, dst41), dst42), -0.1666666666666667);
      float16x8_t m43 =
        vaddq_f16(vaddq_f16(vmulq_n_f16(dst40, 0.041666666666667), vmulq_n_f16(dst41, 0.083333333333333)),
                  vmulq_n_f16(dst42, 0.1666666666666667));
      float16x8_t m44 =
        vaddq_f16(vsubq_f16(vmulq_n_f16(dst40, 0.041666666666667), vmulq_n_f16(dst41, 0.083333333333333)),
                  vmulq_n_f16(dst42, 0.1666666666666667));
      float16x8_t m45 = dst42;

      float16x8_t m50 = vmulq_n_f16(dst50, 0.25);
      float16x8_t m51 = vmulq_n_f16(vaddq_f16(vaddq_f16(dst50, dst51), dst52), -0.1666666666666667);
      float16x8_t m52 = vmulq_n_f16(vaddq_f16(vsubq_f16(dst50, dst51), dst52), -0.1666666666666667);
      float16x8_t m53 =
        vaddq_f16(vaddq_f16(vmulq_n_f16(dst50, 0.041666666666667), vmulq_n_f16(dst51, 0.083333333333333)),
                  vmulq_n_f16(dst52, 0.1666666666666667));
      float16x8_t m54 =
        vaddq_f16(vsubq_f16(vmulq_n_f16(dst50, 0.041666666666667), vmulq_n_f16(dst51, 0.083333333333333)),
                  vmulq_n_f16(dst52, 0.1666666666666667));
      float16x8_t m55 = dst52;

      dst_ic8_ptr[0] = m00[0];
      dst_ic8_ptr[4] = m00[1];
      dst_ic8_ptr[8] = m00[2];
      dst_ic8_ptr[12] = m00[3];
      dst_ic8_ptr[16] = m00[4];
      dst_ic8_ptr[20] = m00[5];
      dst_ic8_ptr[24] = m00[6];
      dst_ic8_ptr[28] = m00[7];

      dst_ic8_ptr[0 + dst_step] = m01[0];
      dst_ic8_ptr[4 + dst_step] = m01[1];
      dst_ic8_ptr[8 + dst_step] = m01[2];
      dst_ic8_ptr[12 + dst_step] = m01[3];
      dst_ic8_ptr[16 + dst_step] = m01[4];
      dst_ic8_ptr[20 + dst_step] = m01[5];
      dst_ic8_ptr[24 + dst_step] = m01[6];
      dst_ic8_ptr[28 + dst_step] = m01[7];

      dst_ic8_ptr[0 + 2 * dst_step] = m02[0];
      dst_ic8_ptr[4 + 2 * dst_step] = m02[1];
      dst_ic8_ptr[8 + 2 * dst_step] = m02[2];
      dst_ic8_ptr[12 + 2 * dst_step] = m02[3];
      dst_ic8_ptr[16 + 2 * dst_step] = m02[4];
      dst_ic8_ptr[20 + 2 * dst_step] = m02[5];
      dst_ic8_ptr[24 + 2 * dst_step] = m02[6];
      dst_ic8_ptr[28 + 2 * dst_step] = m02[7];

      dst_ic8_ptr[0 + 3 * dst_step] = m03[0];
      dst_ic8_ptr[4 + 3 * dst_step] = m03[1];
      dst_ic8_ptr[8 + 3 * dst_step] = m03[2];
      dst_ic8_ptr[12 + 3 * dst_step] = m03[3];
      dst_ic8_ptr[16 + 3 * dst_step] = m03[4];
      dst_ic8_ptr[20 + 3 * dst_step] = m03[5];
      dst_ic8_ptr[24 + 3 * dst_step] = m03[6];
      dst_ic8_ptr[28 + 3 * dst_step] = m03[7];

      dst_ic8_ptr[0 + 4 * dst_step] = m04[0];
      dst_ic8_ptr[4 + 4 * dst_step] = m04[1];
      dst_ic8_ptr[8 + 4 * dst_step] = m04[2];
      dst_ic8_ptr[12 + 4 * dst_step] = m04[3];
      dst_ic8_ptr[16 + 4 * dst_step] = m04[4];
      dst_ic8_ptr[20 + 4 * dst_step] = m04[5];
      dst_ic8_ptr[24 + 4 * dst_step] = m04[6];
      dst_ic8_ptr[28 + 4 * dst_step] = m04[7];

      dst_ic8_ptr[0 + 5 * dst_step] = m05[0];
      dst_ic8_ptr[4 + 5 * dst_step] = m05[1];
      dst_ic8_ptr[8 + 5 * dst_step] = m05[2];
      dst_ic8_ptr[12 + 5 * dst_step] = m05[3];
      dst_ic8_ptr[16 + 5 * dst_step] = m05[4];
      dst_ic8_ptr[20 + 5 * dst_step] = m05[5];
      dst_ic8_ptr[24 + 5 * dst_step] = m05[6];
      dst_ic8_ptr[28 + 5 * dst_step] = m05[7];

      dst_ic8_ptr[0 + 6 * dst_step] = m10[0];
      dst_ic8_ptr[4 + 6 * dst_step] = m10[1];
      dst_ic8_ptr[8 + 6 * dst_step] = m10[2];
      dst_ic8_ptr[12 + 6 * dst_step] = m10[3];
      dst_ic8_ptr[16 + 6 * dst_step] = m10[4];
      dst_ic8_ptr[20 + 6 * dst_step] = m10[5];
      dst_ic8_ptr[24 + 6 * dst_step] = m10[6];
      dst_ic8_ptr[28 + 6 * dst_step] = m10[7];

      dst_ic8_ptr[0 + 7 * dst_step] = m11[0];
      dst_ic8_ptr[4 + 7 * dst_step] = m11[1];
      dst_ic8_ptr[8 + 7 * dst_step] = m11[2];
      dst_ic8_ptr[12 + 7 * dst_step] = m11[3];
      dst_ic8_ptr[16 + 7 * dst_step] = m11[4];
      dst_ic8_ptr[20 + 7 * dst_step] = m11[5];
      dst_ic8_ptr[24 + 7 * dst_step] = m11[6];
      dst_ic8_ptr[28 + 7 * dst_step] = m11[7];

      dst_ic8_ptr[0 + 8 * dst_step] = m12[0];
      dst_ic8_ptr[4 + 8 * dst_step] = m12[1];
      dst_ic8_ptr[8 + 8 * dst_step] = m12[2];
      dst_ic8_ptr[12 + 8 * dst_step] = m12[3];
      dst_ic8_ptr[16 + 8 * dst_step] = m12[4];
      dst_ic8_ptr[20 + 8 * dst_step] = m12[5];
      dst_ic8_ptr[24 + 8 * dst_step] = m12[6];
      dst_ic8_ptr[28 + 8 * dst_step] = m12[7];

      dst_ic8_ptr[0 + 9 * dst_step] = m13[0];
      dst_ic8_ptr[4 + 9 * dst_step] = m13[1];
      dst_ic8_ptr[8 + 9 * dst_step] = m13[2];
      dst_ic8_ptr[12 + 9 * dst_step] = m13[3];
      dst_ic8_ptr[16 + 9 * dst_step] = m13[4];
      dst_ic8_ptr[20 + 9 * dst_step] = m13[5];
      dst_ic8_ptr[24 + 9 * dst_step] = m13[6];
      dst_ic8_ptr[28 + 9 * dst_step] = m13[7];

      dst_ic8_ptr[0 + 10 * dst_step] = m14[0];
      dst_ic8_ptr[4 + 10 * dst_step] = m14[1];
      dst_ic8_ptr[8 + 10 * dst_step] = m14[2];
      dst_ic8_ptr[12 + 10 * dst_step] = m14[3];
      dst_ic8_ptr[16 + 10 * dst_step] = m14[4];
      dst_ic8_ptr[20 + 10 * dst_step] = m14[5];
      dst_ic8_ptr[24 + 10 * dst_step] = m14[6];
      dst_ic8_ptr[28 + 10 * dst_step] = m14[7];

      dst_ic8_ptr[0 + 11 * dst_step] = m15[0];
      dst_ic8_ptr[4 + 11 * dst_step] = m15[1];
      dst_ic8_ptr[8 + 11 * dst_step] = m15[2];
      dst_ic8_ptr[12 + 11 * dst_step] = m15[3];
      dst_ic8_ptr[16 + 11 * dst_step] = m15[4];
      dst_ic8_ptr[20 + 11 * dst_step] = m15[5];
      dst_ic8_ptr[24 + 11 * dst_step] = m15[6];
      dst_ic8_ptr[28 + 11 * dst_step] = m15[7];

      dst_ic8_ptr[0 + 12 * dst_step] = m20[0];
      dst_ic8_ptr[4 + 12 * dst_step] = m20[1];
      dst_ic8_ptr[8 + 12 * dst_step] = m20[2];
      dst_ic8_ptr[12 + 12 * dst_step] = m20[3];
      dst_ic8_ptr[16 + 12 * dst_step] = m20[4];
      dst_ic8_ptr[20 + 12 * dst_step] = m20[5];
      dst_ic8_ptr[24 + 12 * dst_step] = m20[6];
      dst_ic8_ptr[28 + 12 * dst_step] = m20[7];

      dst_ic8_ptr[0 + 13 * dst_step] = m21[0];
      dst_ic8_ptr[4 + 13 * dst_step] = m21[1];
      dst_ic8_ptr[8 + 13 * dst_step] = m21[2];
      dst_ic8_ptr[12 + 13 * dst_step] = m21[3];
      dst_ic8_ptr[16 + 13 * dst_step] = m21[4];
      dst_ic8_ptr[20 + 13 * dst_step] = m21[5];
      dst_ic8_ptr[24 + 13 * dst_step] = m21[6];
      dst_ic8_ptr[28 + 13 * dst_step] = m21[7];

      dst_ic8_ptr[0 + 14 * dst_step] = m22[0];
      dst_ic8_ptr[4 + 14 * dst_step] = m22[1];
      dst_ic8_ptr[8 + 14 * dst_step] = m22[2];
      dst_ic8_ptr[12 + 14 * dst_step] = m22[3];
      dst_ic8_ptr[16 + 14 * dst_step] = m22[4];
      dst_ic8_ptr[20 + 14 * dst_step] = m22[5];
      dst_ic8_ptr[24 + 14 * dst_step] = m22[6];
      dst_ic8_ptr[28 + 14 * dst_step] = m22[7];

      dst_ic8_ptr[0 + 15 * dst_step] = m23[0];
      dst_ic8_ptr[4 + 15 * dst_step] = m23[1];
      dst_ic8_ptr[8 + 15 * dst_step] = m23[2];
      dst_ic8_ptr[12 + 15 * dst_step] = m23[3];
      dst_ic8_ptr[16 + 15 * dst_step] = m23[4];
      dst_ic8_ptr[20 + 15 * dst_step] = m23[5];
      dst_ic8_ptr[24 + 15 * dst_step] = m23[6];
      dst_ic8_ptr[28 + 15 * dst_step] = m23[7];

      dst_ic8_ptr[0 + 16 * dst_step] = m24[0];
      dst_ic8_ptr[4 + 16 * dst_step] = m24[1];
      dst_ic8_ptr[8 + 16 * dst_step] = m24[2];
      dst_ic8_ptr[12 + 16 * dst_step] = m24[3];
      dst_ic8_ptr[16 + 16 * dst_step] = m24[4];
      dst_ic8_ptr[20 + 16 * dst_step] = m24[5];
      dst_ic8_ptr[24 + 16 * dst_step] = m24[6];
      dst_ic8_ptr[28 + 16 * dst_step] = m24[7];

      dst_ic8_ptr[0 + 17 * dst_step] = m25[0];
      dst_ic8_ptr[4 + 17 * dst_step] = m25[1];
      dst_ic8_ptr[8 + 17 * dst_step] = m25[2];
      dst_ic8_ptr[12 + 17 * dst_step] = m25[3];
      dst_ic8_ptr[16 + 17 * dst_step] = m25[4];
      dst_ic8_ptr[20 + 17 * dst_step] = m25[5];
      dst_ic8_ptr[24 + 17 * dst_step] = m25[6];
      dst_ic8_ptr[28 + 17 * dst_step] = m25[7];

      dst_ic8_ptr[0 + 18 * dst_step] = m30[0];
      dst_ic8_ptr[4 + 18 * dst_step] = m30[1];
      dst_ic8_ptr[8 + 18 * dst_step] = m30[2];
      dst_ic8_ptr[12 + 18 * dst_step] = m30[3];
      dst_ic8_ptr[16 + 18 * dst_step] = m30[4];
      dst_ic8_ptr[20 + 18 * dst_step] = m30[5];
      dst_ic8_ptr[24 + 18 * dst_step] = m30[6];
      dst_ic8_ptr[28 + 18 * dst_step] = m30[7];

      dst_ic8_ptr[0 + 19 * dst_step] = m31[0];
      dst_ic8_ptr[4 + 19 * dst_step] = m31[1];
      dst_ic8_ptr[8 + 19 * dst_step] = m31[2];
      dst_ic8_ptr[12 + 19 * dst_step] = m31[3];
      dst_ic8_ptr[16 + 19 * dst_step] = m31[4];
      dst_ic8_ptr[20 + 19 * dst_step] = m31[5];
      dst_ic8_ptr[24 + 19 * dst_step] = m31[6];
      dst_ic8_ptr[28 + 19 * dst_step] = m31[7];

      dst_ic8_ptr[0 + 20 * dst_step] = m32[0];
      dst_ic8_ptr[4 + 20 * dst_step] = m32[1];
      dst_ic8_ptr[8 + 20 * dst_step] = m32[2];
      dst_ic8_ptr[12 + 20 * dst_step] = m32[3];
      dst_ic8_ptr[16 + 20 * dst_step] = m32[4];
      dst_ic8_ptr[20 + 20 * dst_step] = m32[5];
      dst_ic8_ptr[24 + 20 * dst_step] = m32[6];
      dst_ic8_ptr[28 + 20 * dst_step] = m32[7];

      dst_ic8_ptr[0 + 21 * dst_step] = m33[0];
      dst_ic8_ptr[4 + 21 * dst_step] = m33[1];
      dst_ic8_ptr[8 + 21 * dst_step] = m33[2];
      dst_ic8_ptr[12 + 21 * dst_step] = m33[3];
      dst_ic8_ptr[16 + 21 * dst_step] = m33[4];
      dst_ic8_ptr[20 + 21 * dst_step] = m33[5];
      dst_ic8_ptr[24 + 21 * dst_step] = m33[6];
      dst_ic8_ptr[28 + 21 * dst_step] = m33[7];

      dst_ic8_ptr[0 + 22 * dst_step] = m34[0];
      dst_ic8_ptr[4 + 22 * dst_step] = m34[1];
      dst_ic8_ptr[8 + 22 * dst_step] = m34[2];
      dst_ic8_ptr[12 + 22 * dst_step] = m34[3];
      dst_ic8_ptr[16 + 22 * dst_step] = m34[4];
      dst_ic8_ptr[20 + 22 * dst_step] = m34[5];
      dst_ic8_ptr[24 + 22 * dst_step] = m34[6];
      dst_ic8_ptr[28 + 22 * dst_step] = m34[7];

      dst_ic8_ptr[0 + 23 * dst_step] = m35[0];
      dst_ic8_ptr[4 + 23 * dst_step] = m35[1];
      dst_ic8_ptr[8 + 23 * dst_step] = m35[2];
      dst_ic8_ptr[12 + 23 * dst_step] = m35[3];
      dst_ic8_ptr[16 + 23 * dst_step] = m35[4];
      dst_ic8_ptr[20 + 23 * dst_step] = m35[5];
      dst_ic8_ptr[24 + 23 * dst_step] = m35[6];
      dst_ic8_ptr[28 + 23 * dst_step] = m35[7];

      dst_ic8_ptr[0 + 24 * dst_step] = m40[0];
      dst_ic8_ptr[4 + 24 * dst_step] = m40[1];
      dst_ic8_ptr[8 + 24 * dst_step] = m40[2];
      dst_ic8_ptr[12 + 24 * dst_step] = m40[3];
      dst_ic8_ptr[16 + 24 * dst_step] = m40[4];
      dst_ic8_ptr[20 + 24 * dst_step] = m40[5];
      dst_ic8_ptr[24 + 24 * dst_step] = m40[6];
      dst_ic8_ptr[28 + 24 * dst_step] = m40[7];

      dst_ic8_ptr[0 + 25 * dst_step] = m41[0];
      dst_ic8_ptr[4 + 25 * dst_step] = m41[1];
      dst_ic8_ptr[8 + 25 * dst_step] = m41[2];
      dst_ic8_ptr[12 + 25 * dst_step] = m41[3];
      dst_ic8_ptr[16 + 25 * dst_step] = m41[4];
      dst_ic8_ptr[20 + 25 * dst_step] = m41[5];
      dst_ic8_ptr[24 + 25 * dst_step] = m41[6];
      dst_ic8_ptr[28 + 25 * dst_step] = m41[7];

      dst_ic8_ptr[0 + 26 * dst_step] = m42[0];
      dst_ic8_ptr[4 + 26 * dst_step] = m42[1];
      dst_ic8_ptr[8 + 26 * dst_step] = m42[2];
      dst_ic8_ptr[12 + 26 * dst_step] = m42[3];
      dst_ic8_ptr[16 + 26 * dst_step] = m42[4];
      dst_ic8_ptr[20 + 26 * dst_step] = m42[5];
      dst_ic8_ptr[24 + 26 * dst_step] = m42[6];
      dst_ic8_ptr[28 + 26 * dst_step] = m42[7];

      dst_ic8_ptr[0 + 27 * dst_step] = m43[0];
      dst_ic8_ptr[4 + 27 * dst_step] = m43[1];
      dst_ic8_ptr[8 + 27 * dst_step] = m43[2];
      dst_ic8_ptr[12 + 27 * dst_step] = m43[3];
      dst_ic8_ptr[16 + 27 * dst_step] = m43[4];
      dst_ic8_ptr[20 + 27 * dst_step] = m43[5];
      dst_ic8_ptr[24 + 27 * dst_step] = m43[6];
      dst_ic8_ptr[28 + 27 * dst_step] = m43[7];

      dst_ic8_ptr[0 + 28 * dst_step] = m44[0];
      dst_ic8_ptr[4 + 28 * dst_step] = m44[1];
      dst_ic8_ptr[8 + 28 * dst_step] = m44[2];
      dst_ic8_ptr[12 + 28 * dst_step] = m44[3];
      dst_ic8_ptr[16 + 28 * dst_step] = m44[4];
      dst_ic8_ptr[20 + 28 * dst_step] = m44[5];
      dst_ic8_ptr[24 + 28 * dst_step] = m44[6];
      dst_ic8_ptr[28 + 28 * dst_step] = m44[7];

      dst_ic8_ptr[0 + 29 * dst_step] = m45[0];
      dst_ic8_ptr[4 + 29 * dst_step] = m45[1];
      dst_ic8_ptr[8 + 29 * dst_step] = m45[2];
      dst_ic8_ptr[12 + 29 * dst_step] = m45[3];
      dst_ic8_ptr[16 + 29 * dst_step] = m45[4];
      dst_ic8_ptr[20 + 29 * dst_step] = m45[5];
      dst_ic8_ptr[24 + 29 * dst_step] = m45[6];
      dst_ic8_ptr[28 + 29 * dst_step] = m45[7];

      dst_ic8_ptr[0 + 30 * dst_step] = m50[0];
      dst_ic8_ptr[4 + 30 * dst_step] = m50[1];
      dst_ic8_ptr[8 + 30 * dst_step] = m50[2];
      dst_ic8_ptr[12 + 30 * dst_step] = m50[3];
      dst_ic8_ptr[16 + 30 * dst_step] = m50[4];
      dst_ic8_ptr[20 + 30 * dst_step] = m50[5];
      dst_ic8_ptr[24 + 30 * dst_step] = m50[6];
      dst_ic8_ptr[28 + 30 * dst_step] = m50[7];

      dst_ic8_ptr[0 + 31 * dst_step] = m51[0];
      dst_ic8_ptr[4 + 31 * dst_step] = m51[1];
      dst_ic8_ptr[8 + 31 * dst_step] = m51[2];
      dst_ic8_ptr[12 + 31 * dst_step] = m51[3];
      dst_ic8_ptr[16 + 31 * dst_step] = m51[4];
      dst_ic8_ptr[20 + 31 * dst_step] = m51[5];
      dst_ic8_ptr[24 + 31 * dst_step] = m51[6];
      dst_ic8_ptr[28 + 31 * dst_step] = m51[7];

      dst_ic8_ptr[0 + 32 * dst_step] = m52[0];
      dst_ic8_ptr[4 + 32 * dst_step] = m52[1];
      dst_ic8_ptr[8 + 32 * dst_step] = m52[2];
      dst_ic8_ptr[12 + 32 * dst_step] = m52[3];
      dst_ic8_ptr[16 + 32 * dst_step] = m52[4];
      dst_ic8_ptr[20 + 32 * dst_step] = m52[5];
      dst_ic8_ptr[24 + 32 * dst_step] = m52[6];
      dst_ic8_ptr[28 + 32 * dst_step] = m52[7];

      dst_ic8_ptr[0 + 33 * dst_step] = m53[0];
      dst_ic8_ptr[4 + 33 * dst_step] = m53[1];
      dst_ic8_ptr[8 + 33 * dst_step] = m53[2];
      dst_ic8_ptr[12 + 33 * dst_step] = m53[3];
      dst_ic8_ptr[16 + 33 * dst_step] = m53[4];
      dst_ic8_ptr[20 + 33 * dst_step] = m53[5];
      dst_ic8_ptr[24 + 33 * dst_step] = m53[6];
      dst_ic8_ptr[28 + 33 * dst_step] = m53[7];

      dst_ic8_ptr[0 + 34 * dst_step] = m54[0];
      dst_ic8_ptr[4 + 34 * dst_step] = m54[1];
      dst_ic8_ptr[8 + 34 * dst_step] = m54[2];
      dst_ic8_ptr[12 + 34 * dst_step] = m54[3];
      dst_ic8_ptr[16 + 34 * dst_step] = m54[4];
      dst_ic8_ptr[20 + 34 * dst_step] = m54[5];
      dst_ic8_ptr[24 + 34 * dst_step] = m54[6];
      dst_ic8_ptr[28 + 34 * dst_step] = m54[7];

      dst_ic8_ptr[0 + 35 * dst_step] = m55[0];
      dst_ic8_ptr[4 + 35 * dst_step] = m55[1];
      dst_ic8_ptr[8 + 35 * dst_step] = m55[2];
      dst_ic8_ptr[12 + 35 * dst_step] = m55[3];
      dst_ic8_ptr[16 + 35 * dst_step] = m55[4];
      dst_ic8_ptr[20 + 35 * dst_step] = m55[5];
      dst_ic8_ptr[24 + 35 * dst_step] = m55[6];
      dst_ic8_ptr[28 + 35 * dst_step] = m55[7];
#else
      for (int j = 0; j < C8NUM; j++) {
        auto local_ptr = src_ic8_ptr + j;
        float16_t dst00 = local_ptr[0] * 0.25f;
        float16_t dst01 = (local_ptr + 8)[0] * 0.25f;
        float16_t dst02 = (local_ptr + 16)[0] * 0.25f;

        float16_t dst10 = (local_ptr[0] + (local_ptr + 24)[0] + (local_ptr + 48)[0]) * -0.1666666666666667f;
        float16_t dst11 = ((local_ptr + 8)[0] + (local_ptr + 32)[0] + (local_ptr + 56)[0]) * -0.1666666666666667f;
        float16_t dst12 = ((local_ptr + 16)[0] + (local_ptr + 40)[0] + (local_ptr + 64)[0]) * -0.1666666666666667f;

        float16_t dst20 = (local_ptr[0] - (local_ptr + 8)[0] + (local_ptr + 16)[0]) * -0.1666666666666667f;
        float16_t dst21 = ((local_ptr + 8)[0] - (local_ptr + 32)[0] + (local_ptr + 56)[0]) * -0.1666666666666667f;
        float16_t dst22 = ((local_ptr + 16)[0] - (local_ptr + 40)[0] + (local_ptr + 64)[0]) * -0.1666666666666667f;

        float16_t dst30 = local_ptr[0] * 0.041666666666667f + (local_ptr + 24)[0] * 0.083333333333333f +
                          (local_ptr + 48)[0] * 0.1666666666666667f;
        float16_t dst31 = (local_ptr + 8)[0] * 0.041666666666667f + (local_ptr + 32)[0] * 0.083333333333333f +
                          (local_ptr + 56)[0] * 0.1666666666666667f;
        float16_t dst32 = (local_ptr + 16)[0] * 0.041666666666667f + (local_ptr + 40)[0] * 0.083333333333333f +
                          (local_ptr + 64)[0] * 0.1666666666666667f;

        float16_t dst40 = local_ptr[0] * 0.041666666666667f - (local_ptr + 24)[0] * 0.083333333333333f +
                          (local_ptr + 48)[0] * 0.1666666666666667f;
        float16_t dst41 = (local_ptr + 8)[0] * 0.041666666666667f - (local_ptr + 32)[0] * 0.083333333333333f +
                          (local_ptr + 56)[0] * 0.1666666666666667f;
        float16_t dst42 = (local_ptr + 16)[0] * 0.041666666666667f - (local_ptr + 40)[0] * 0.083333333333333f +
                          (local_ptr + 64)[0] * 0.1666666666666667f;

        float16_t dst50 = (local_ptr + 48)[0];
        float16_t dst51 = (local_ptr + 56)[0];
        float16_t dst52 = (local_ptr + 64)[0];

        float16_t m00 = dst00 * 0.25f;
        float16_t m01 = (dst00 + dst01 + dst02) * -0.1666666666666667f;
        float16_t m02 = (dst00 - dst01 + dst02) * -0.1666666666666667f;
        float16_t m03 = dst00 * 0.041666666666667f + dst01 * 0.083333333333333f + dst02 * 0.1666666666666667f;
        float16_t m04 = dst00 * 0.041666666666667f - dst01 * 0.083333333333333f + dst02 * 0.1666666666666667f;
        float16_t m05 = dst02;

        float16_t m10 = dst10 * 0.25f;
        float16_t m11 = (dst10 + dst11 + dst12) * -0.1666666666666667f;
        float16_t m12 = (dst10 - dst11 + dst12) * -0.1666666666666667f;
        float16_t m13 = dst10 * 0.041666666666667f + dst11 * 0.083333333333333f + dst12 * 0.1666666666666667f;
        float16_t m14 = dst10 * 0.041666666666667f - dst11 * 0.083333333333333f + dst12 * 0.1666666666666667f;
        float16_t m15 = dst12;

        float16_t m20 = dst20 * 0.25f;
        float16_t m21 = (dst20 + dst21 + dst22) * -0.1666666666666667f;
        float16_t m22 = (dst20 - dst21 + dst22) * -0.1666666666666667f;
        float16_t m23 = dst20 * 0.041666666666667f + dst21 * 0.083333333333333f + dst22 * 0.1666666666666667f;
        float16_t m24 = dst20 * 0.041666666666667f - dst21 * 0.083333333333333f + dst22 * 0.1666666666666667f;
        float16_t m25 = dst22;

        float16_t m30 = dst30 * 0.25f;
        float16_t m31 = (dst30 + dst31 + dst32) * -0.1666666666666667f;
        float16_t m32 = (dst30 - dst31 + dst32) * -0.1666666666666667f;
        float16_t m33 = dst30 * 0.041666666666667f + dst31 * 0.083333333333333f + dst32 * 0.1666666666666667f;
        float16_t m34 = dst30 * 0.041666666666667f - dst31 * 0.083333333333333f + dst32 * 0.1666666666666667f;
        float16_t m35 = dst32;

        float16_t m40 = dst40 * 0.25f;
        float16_t m41 = (dst40 + dst41 + dst42) * -0.1666666666666667f;
        float16_t m42 = (dst40 - dst41 + dst42) * -0.1666666666666667f;
        float16_t m43 = dst40 * 0.041666666666667f + dst41 * 0.083333333333333f + dst42 * 0.1666666666666667f;
        float16_t m44 = dst40 * 0.041666666666667f - dst41 * 0.083333333333333f + dst42 * 0.1666666666666667f;
        float16_t m45 = dst42;

        float16_t m50 = dst50 * 0.25f;
        float16_t m51 = (dst50 + dst51 + dst52) * -0.1666666666666667f;
        float16_t m52 = (dst50 - dst51 + dst52) * -0.1666666666666667f;
        float16_t m53 = dst50 * 0.041666666666667f + dst51 * 0.083333333333333f + dst52 * 0.1666666666666667f;
        float16_t m54 = dst50 * 0.041666666666667f - dst51 * 0.083333333333333f + dst52 * 0.1666666666666667f;
        float16_t m55 = dst52;

        *(dst_ic8_ptr + j * 8) = m00;
        *(dst_ic8_ptr + j * 8 + dst_step) = m01;
        *(dst_ic8_ptr + j * 8 + 2 * dst_step) = m02;
        *(dst_ic8_ptr + j * 8 + 3 * dst_step) = m03;
        *(dst_ic8_ptr + j * 8 + 4 * dst_step) = m04;
        *(dst_ic8_ptr + j * 8 + 5 * dst_step) = m05;

        *(dst_ic8_ptr + j * 8 + 6 * dst_step) = m10;
        *(dst_ic8_ptr + j * 8 + 7 * dst_step) = m11;
        *(dst_ic8_ptr + j * 8 + 8 * dst_step) = m12;
        *(dst_ic8_ptr + j * 8 + 9 * dst_step) = m13;
        *(dst_ic8_ptr + j * 8 + 10 * dst_step) = m14;
        *(dst_ic8_ptr + j * 8 + 11 * dst_step) = m15;

        *(dst_ic8_ptr + j * 8 + 12 * dst_step) = m20;
        *(dst_ic8_ptr + j * 8 + 13 * dst_step) = m21;
        *(dst_ic8_ptr + j * 8 + 14 * dst_step) = m22;
        *(dst_ic8_ptr + j * 8 + 15 * dst_step) = m23;
        *(dst_ic8_ptr + j * 8 + 16 * dst_step) = m24;
        *(dst_ic8_ptr + j * 8 + 17 * dst_step) = m25;

        *(dst_ic8_ptr + j * 8 + 18 * dst_step) = m30;
        *(dst_ic8_ptr + j * 8 + 19 * dst_step) = m31;
        *(dst_ic8_ptr + j * 8 + 20 * dst_step) = m32;
        *(dst_ic8_ptr + j * 8 + 21 * dst_step) = m33;
        *(dst_ic8_ptr + j * 8 + 22 * dst_step) = m34;
        *(dst_ic8_ptr + j * 8 + 23 * dst_step) = m35;

        *(dst_ic8_ptr + j * 8 + 24 * dst_step) = m40;
        *(dst_ic8_ptr + j * 8 + 25 * dst_step) = m41;
        *(dst_ic8_ptr + j * 8 + 26 * dst_step) = m42;
        *(dst_ic8_ptr + j * 8 + 27 * dst_step) = m43;
        *(dst_ic8_ptr + j * 8 + 28 * dst_step) = m44;
        *(dst_ic8_ptr + j * 8 + 29 * dst_step) = m45;

        *(dst_ic8_ptr + j * 8 + 30 * dst_step) = m50;
        *(dst_ic8_ptr + j * 8 + 31 * dst_step) = m51;
        *(dst_ic8_ptr + j * 8 + 32 * dst_step) = m52;
        *(dst_ic8_ptr + j * 8 + 33 * dst_step) = m53;
        *(dst_ic8_ptr + j * 8 + 34 * dst_step) = m54;
        *(dst_ic8_ptr + j * 8 + 35 * dst_step) = m55;
      }
#endif
    }
  }
}

void Conv3x3OutputUnit(const float16_t *gemm_out, const float16_t *bias_data, float16_t *output_data, bool h_not_bound,
                       bool w_not_bound, int output_w, int real_num, ConvParameter *conv_param) {
  // matrix AT
  // [1, 1, 1, 1, 1,0
  // 0, 1, -1, 2, -2, 0
  // 0, 1, 1, 4, 4, 0
  // 0, 1, -1, 8, -8, 1]
  int new_output_channel = UP_DIV(conv_param->output_channel_, C8NUM) * C8NUM;

#ifdef ENABLE_ARM
  float16x8_t bias_ptr = vld1q_f16(bias_data);

  float16x8_t s00 = vld1q_f16(gemm_out);
  float16x8_t s01 = vld1q_f16(gemm_out + 8);
  float16x8_t s02 = vld1q_f16(gemm_out + 2 * 8);
  float16x8_t s03 = vld1q_f16(gemm_out + 3 * 8);
  float16x8_t s04 = vld1q_f16(gemm_out + 4 * 8);
  float16x8_t s05 = vld1q_f16(gemm_out + 5 * 8);

  float16x8_t s10 = vld1q_f16(gemm_out + 6 * 8);
  float16x8_t s11 = vld1q_f16(gemm_out + 7 * 8);
  float16x8_t s12 = vld1q_f16(gemm_out + 8 * 8);
  float16x8_t s13 = vld1q_f16(gemm_out + 9 * 8);
  float16x8_t s14 = vld1q_f16(gemm_out + 10 * 8);
  float16x8_t s15 = vld1q_f16(gemm_out + 11 * 8);

  float16x8_t s20 = vld1q_f16(gemm_out + 12 * 8);
  float16x8_t s21 = vld1q_f16(gemm_out + 13 * 8);
  float16x8_t s22 = vld1q_f16(gemm_out + 14 * 8);
  float16x8_t s23 = vld1q_f16(gemm_out + 15 * 8);
  float16x8_t s24 = vld1q_f16(gemm_out + 16 * 8);
  float16x8_t s25 = vld1q_f16(gemm_out + 17 * 8);

  float16x8_t s30 = vld1q_f16(gemm_out + 18 * 8);
  float16x8_t s31 = vld1q_f16(gemm_out + 19 * 8);
  float16x8_t s32 = vld1q_f16(gemm_out + 20 * 8);
  float16x8_t s33 = vld1q_f16(gemm_out + 21 * 8);
  float16x8_t s34 = vld1q_f16(gemm_out + 22 * 8);
  float16x8_t s35 = vld1q_f16(gemm_out + 23 * 8);

  float16x8_t s40 = vld1q_f16(gemm_out + 24 * 8);
  float16x8_t s41 = vld1q_f16(gemm_out + 25 * 8);
  float16x8_t s42 = vld1q_f16(gemm_out + 26 * 8);
  float16x8_t s43 = vld1q_f16(gemm_out + 27 * 8);
  float16x8_t s44 = vld1q_f16(gemm_out + 28 * 8);
  float16x8_t s45 = vld1q_f16(gemm_out + 29 * 8);

  float16x8_t s50 = vld1q_f16(gemm_out + 30 * 8);
  float16x8_t s51 = vld1q_f16(gemm_out + 31 * 8);
  float16x8_t s52 = vld1q_f16(gemm_out + 32 * 8);
  float16x8_t s53 = vld1q_f16(gemm_out + 33 * 8);
  float16x8_t s54 = vld1q_f16(gemm_out + 34 * 8);
  float16x8_t s55 = vld1q_f16(gemm_out + 35 * 8);

  float16x8_t t00 = vaddq_f16(vaddq_f16(vaddq_f16(s00, s10), vaddq_f16(s20, s30)), s40);
  float16x8_t t01 = vaddq_f16(vaddq_f16(vaddq_f16(s01, s11), vaddq_f16(s21, s31)), s41);
  float16x8_t t02 = vaddq_f16(vaddq_f16(vaddq_f16(s02, s12), vaddq_f16(s22, s32)), s42);
  float16x8_t t03 = vaddq_f16(vaddq_f16(vaddq_f16(s03, s13), vaddq_f16(s23, s33)), s43);
  float16x8_t t04 = vaddq_f16(vaddq_f16(vaddq_f16(s04, s14), vaddq_f16(s24, s34)), s44);
  float16x8_t t05 = vaddq_f16(vaddq_f16(vaddq_f16(s05, s15), vaddq_f16(s25, s35)), s45);

  float16x8_t t10 = vaddq_f16(vsubq_s32(s10, s20), vmulq_n_f16(vsubq_s32(s30, s40), 2));
  float16x8_t t11 = vaddq_f16(vsubq_s32(s11, s21), vmulq_n_f16(vsubq_s32(s31, s41), 2));
  float16x8_t t12 = vaddq_f16(vsubq_s32(s12, s22), vmulq_n_f16(vsubq_s32(s32, s42), 2));
  float16x8_t t13 = vaddq_f16(vsubq_s32(s13, s23), vmulq_n_f16(vsubq_s32(s33, s43), 2));
  float16x8_t t14 = vaddq_f16(vsubq_s32(s14, s24), vmulq_n_f16(vsubq_s32(s34, s44), 2));
  float16x8_t t15 = vaddq_f16(vsubq_s32(s15, s25), vmulq_n_f16(vsubq_s32(s35, s45), 2));

  float16x8_t t20 = vaddq_f16(vaddq_f16(s10, s20), vmulq_n_f16(vaddq_f16(s30, s40), 4));
  float16x8_t t21 = vaddq_f16(vaddq_f16(s11, s21), vmulq_n_f16(vaddq_f16(s31, s41), 4));
  float16x8_t t22 = vaddq_f16(vaddq_f16(s12, s22), vmulq_n_f16(vaddq_f16(s32, s42), 4));
  float16x8_t t23 = vaddq_f16(vaddq_f16(s13, s23), vmulq_n_f16(vaddq_f16(s33, s43), 4));
  float16x8_t t24 = vaddq_f16(vaddq_f16(s14, s24), vmulq_n_f16(vaddq_f16(s34, s44), 4));
  float16x8_t t25 = vaddq_f16(vaddq_f16(s15, s25), vmulq_n_f16(vaddq_f16(s35, s45), 4));

  float16x8_t t30 = vaddq_f16(vaddq_f16(vsubq_s32(s10, s20), vmulq_n_f16(vsubq_f16(s30, s40), 8)), s50);
  float16x8_t t31 = vaddq_f16(vaddq_f16(vsubq_s32(s11, s21), vmulq_n_f16(vsubq_f16(s31, s41), 8)), s51);
  float16x8_t t32 = vaddq_f16(vaddq_f16(vsubq_s32(s12, s22), vmulq_n_f16(vsubq_f16(s32, s42), 8)), s52);
  float16x8_t t33 = vaddq_f16(vaddq_f16(vsubq_s32(s13, s23), vmulq_n_f16(vsubq_f16(s33, s43), 8)), s53);
  float16x8_t t34 = vaddq_f16(vaddq_f16(vsubq_s32(s14, s24), vmulq_n_f16(vsubq_f16(s34, s44), 8)), s54);
  float16x8_t t35 = vaddq_f16(vaddq_f16(vsubq_s32(s15, s25), vmulq_n_f16(vsubq_f16(s35, s45), 8)), s55);

  float16x8_t d00 = vaddq_f16(vaddq_f16(vaddq_f16(t00, t01), vaddq_f16(t02, t03)), t04);
  float16x8_t d01 = vaddq_f16(vsubq_f16(t01, t02), vmulq_n_f16(vsubq_f16(t03, t04), 2));
  float16x8_t d02 = vaddq_f16(vaddq_f16(t01, t02), vmulq_n_f16(vaddq_f16(t03, t05), 4));
  float16x8_t d03 = vaddq_f16(vaddq_f16(vsubq_f16(t01, t02), vmulq_n_f16(vsubq_f16(t03, t04), 8)), t05);

  float16x8_t d10 = vaddq_f16(vaddq_f16(vaddq_f16(t10, t11), vaddq_f16(t12, t13)), t14);
  float16x8_t d11 = vaddq_f16(vsubq_f16(t11, t12), vmulq_n_f16(vsubq_f16(t13, t14), 2));
  float16x8_t d11 = vaddq_f16(vaddq_f16(t11, t12), vmulq_n_f16(vaddq_f16(t13, t14), 4));
  float16x8_t d11 = vaddq_f16(vaddq_f16(vsubq_f16(t11, t12), vmulq_n_f16(vsubq_f16(t13, t14), 8)), t15);

  float16x8_t d20 = vaddq_f16(vaddq_f16(vaddq_f16(t20, t21), vaddq_f16(t22, t23)), t24);
  float16x8_t d21 = vaddq_f16(vsubq_f16(t21, t22), vmulq_n_f16(vsubq_f16(t23, t24), 2));
  float16x8_t d21 = vaddq_f16(vaddq_f16(t21, t22), vmulq_n_f16(vaddq_f16(t23, t24), 4));
  float16x8_t d21 = vaddq_f16(vaddq_f16(vsubq_f16(t21, t22), vmulq_n_f16(vsubq_f16(t23, t24), 8)), t25);

  float16x8_t d30 = vaddq_f16(vaddq_f16(vaddq_f16(t30, t31), vaddq_f16(t32, t33)), t34);
  float16x8_t d31 = vaddq_f16(vsubq_f16(t31, t32), vmulq_n_f16(vsubq_f16(t33, t34), 2));
  float16x8_t d31 = vaddq_f16(vaddq_f16(t31, t32), vmulq_n_f16(vaddq_f16(t33, t34), 4));
  float16x8_t d31 = vaddq_f16(vaddq_f16(vsubq_f16(t31, t32), vmulq_n_f16(vsubq_f16(t33, t34), 8)), t35);

  // todo
  (output_data)[0] = d00[0];
  (output_data + 1)[0] = d00[1];
  (output_data + 2)[0] = d00[2];
  (output_data + 3)[0] = d00[3];
  (output_data + 4)[0] = d00[4];
  (output_data + 5)[0] = d00[5];
  (output_data + 6)[0] = d00[6];
  (output_data + 7)[0] = d00[7];

  if (w_not_bound) {
    *(output_data + new_output_channel) = d01[0];
    *(output_data + new_output_channel + 1) = d01[1];
    *(output_data + new_output_channel + 2) = d01[2];
    *(output_data + new_output_channel + 3) = d01[3];
    *(output_data + new_output_channel + 4) = d01[4];
    *(output_data + new_output_channel + 5) = d01[5];
    *(output_data + new_output_channel + 6) = d01[6];
    *(output_data + new_output_channel + 7) = d01[7];
  }
  if (h_not_bound) {
    *(output_data + output_w * new_output_channel) = d10[0];
    *(output_data + output_w * new_output_channel + 1) = d10[1];
    *(output_data + output_w * new_output_channel + 2) = d10[2];
    *(output_data + output_w * new_output_channel + 3) = d10[3];
    if (w_not_bound) {
      *(output_data + output_w * new_output_channel + new_output_channel) = d11[0];
      *(output_data + output_w * new_output_channel + new_output_channel + 1) = d11[1];
      *(output_data + output_w * new_output_channel + new_output_channel + 2) = d11[2];
      *(output_data + output_w * new_output_channel + new_output_channel + 3) = d11[3];
    }
  }
#else
  for (int i = 0; i < C8NUM; i++) {
    const float16_t *local_ptr = gemm_out + i;
    const float16_t *bias_ptr = bias_data + i;

    float16_t s00 = local_ptr[0];
    float16_t s01 = (local_ptr + 8)[0];
    float16_t s02 = (local_ptr + 2 * 8)[0];
    float16_t s03 = (local_ptr + 3 * 8)[0];
    float16_t s04 = (local_ptr + 4 * 8)[0];
    float16_t s05 = (local_ptr + 5 * 8)[0];

    float16_t s10 = (local_ptr + 6 * 8)[0];
    float16_t s11 = (local_ptr + 7 * 8)[0];
    float16_t s12 = (local_ptr + 8 * 8)[0];
    float16_t s13 = (local_ptr + 9 * 8)[0];
    float16_t s14 = (local_ptr + 10 * 8)[0];
    float16_t s15 = (local_ptr + 11 * 8)[0];

    float16_t s20 = (local_ptr + 12 * 8)[0];
    float16_t s21 = (local_ptr + 13 * 8)[0];
    float16_t s22 = (local_ptr + 14 * 8)[0];
    float16_t s23 = (local_ptr + 15 * 8)[0];
    float16_t s24 = (local_ptr + 16 * 8)[0];
    float16_t s25 = (local_ptr + 17 * 8)[0];

    float16_t s30 = (local_ptr + 18 * 8)[0];
    float16_t s31 = (local_ptr + 19 * 8)[0];
    float16_t s32 = (local_ptr + 20 * 8)[0];
    float16_t s33 = (local_ptr + 21 * 8)[0];
    float16_t s34 = (local_ptr + 22 * 8)[0];
    float16_t s35 = (local_ptr + 23 * 8)[0];

    float16_t s40 = (local_ptr + 24 * 8)[0];
    float16_t s41 = (local_ptr + 25 * 8)[0];
    float16_t s42 = (local_ptr + 26 * 8)[0];
    float16_t s43 = (local_ptr + 27 * 8)[0];
    float16_t s44 = (local_ptr + 28 * 8)[0];
    float16_t s45 = (local_ptr + 29 * 8)[0];

    float16_t s50 = (local_ptr + 30 * 8)[0];
    float16_t s51 = (local_ptr + 31 * 8)[0];
    float16_t s52 = (local_ptr + 32 * 8)[0];
    float16_t s53 = (local_ptr + 33 * 8)[0];
    float16_t s54 = (local_ptr + 34 * 8)[0];
    float16_t s55 = (local_ptr + 35 * 8)[0];

    float16_t t00 = s00 + s10 + s20 + s30 + s40;
    float16_t t01 = s01 + s11 + s21 + s31 + s41;
    float16_t t02 = s02 + s12 + s22 + s32 + s42;
    float16_t t03 = s03 + s13 + s23 + s33 + s43;
    float16_t t04 = s04 + s14 + s24 + s34 + s44;
    float16_t t05 = s05 + s15 + s25 + s35 + s45;

    float16_t t10 = (s10 - s20) + 2 * (s30 - s40);
    float16_t t11 = (s11 - s21) + 2 * (s31 - s41);
    float16_t t12 = (s12 - s22) + 2 * (s32 - s42);
    float16_t t13 = (s13 - s23) + 2 * (s33 - s43);
    float16_t t14 = (s14 - s24) + 2 * (s34 - s44);
    float16_t t15 = (s15 - s25) + 2 * (s35 - s45);

    float16_t t20 = (s10 + s20) + 4 * (s30 + s40);
    float16_t t21 = (s11 + s21) + 4 * (s31 + s41);
    float16_t t22 = (s12 + s22) + 4 * (s32 + s42);
    float16_t t23 = (s13 + s23) + 4 * (s33 + s43);
    float16_t t24 = (s14 + s24) + 4 * (s34 + s44);
    float16_t t25 = (s15 + s25) + 4 * (s35 + s45);

    float16_t t30 = (s10 - s20) + 8 * (s30 - s40) + s50;
    float16_t t31 = (s11 - s21) + 8 * (s31 - s41) + s51;
    float16_t t32 = (s12 - s22) + 8 * (s32 - s42) + s52;
    float16_t t33 = (s13 - s23) + 8 * (s33 - s43) + s53;
    float16_t t34 = (s14 - s24) + 8 * (s34 - s44) + s54;
    float16_t t35 = (s15 - s25) + 8 * (s35 - s45) + s55;

    float16_t d00 = (t00 + t01 + t02 + t03 + t04) + bias_ptr[0];
    float16_t d01 = (t01 - t02) + 2 * (t03 - t04) + bias_ptr[0];
    float16_t d02 = (t01 + t02) + 4 * (t03 + t04) + bias_ptr[0];
    float16_t d03 = (t01 - t02) + 8 * (t03 - t04) + t05 + bias_ptr[0];

    float16_t d10 = (t10 + t11 + t12 + t13 + t14) + bias_ptr[0];
    float16_t d11 = (t11 - t12) + 2 * (t13 - t14) + bias_ptr[0];
    float16_t d12 = (t11 + t12) + 4 * (t13 + t14) + bias_ptr[0];
    float16_t d13 = (t11 - t12) + 8 * (t13 - t14) + t15 + bias_ptr[0];

    float16_t d20 = (t20 + t21 + t22 + t23 + t24) + bias_ptr[0];
    float16_t d21 = (t21 - t22) + 2 * (t23 - t24) + bias_ptr[0];
    float16_t d22 = (t21 + t22) + 4 * (t23 + t24) + bias_ptr[0];
    float16_t d23 = (t21 - t22) + 8 * (t23 - t24) + t25 + bias_ptr[0];

    float16_t d30 = (t30 + t31 + t32 + t33 + t34) + bias_ptr[0];
    float16_t d31 = (t31 - t32) + 2 * (t33 - t34) + bias_ptr[0];
    float16_t d32 = (t31 + t32) + 4 * (t33 + t34) + bias_ptr[0];
    float16_t d33 = (t31 - t32) + 8 * (t33 - t34) + t35 + bias_ptr[0];

    // todo
    (output_data + i)[0] = d00;
    if (w_not_bound) {
      (output_data + i + new_output_channel)[0] = d01;
      (output_data + i + 2 * new_output_channel)[0] = d02;
      (output_data + i + 3 * new_output_channel)[0] = d03;
    }
    if (h_not_bound) {
      (output_data + i + output_w * new_output_channel)[0] = d10;
      if (w_not_bound) {
        (output_data + i + output_w * new_output_channel + new_output_channel)[0] = d11;
      }
    }
  }
#endif
}

void Conv3x3OutputTransform(const float16_t *gemm_out, float16_t *out_data, const float16_t *bias_data, int start_index,
                            int real_cal_num, int out_w_block, ConvParameter *conv_param) {
   int output_channel = conv_param->output_channel_;
  int output_w = conv_param->output_w_;
  int output_h = conv_param->output_h_;
  int oc8 = UP_DIV(output_channel, C8NUM);

  for (int i = 0; i < real_cal_num; i++) {
    int out_w_index = (start_index + i) % out_w_block;
    int out_h_index = (start_index + i) / out_w_block;
    int src_tile_offset = i * oc8 * C4NUM * 36;
    int dst_tile_offset = output_channel * (out_w_index * 4 + out_h_index * 4 * output_w);

    for (int j = 0; j < oc8; j++) {
      int src_oc8_offset = src_tile_offset + j * 36 * C8NUM;
      int dst_oc8_offset = dst_tile_offset + j * C8NUM;
      const float16_t *src_ptr = gemm_out + src_oc8_offset;
      const float16_t *bias_ptr = bias_data + j * C8NUM;
      float16_t *dst_ptr = out_data + dst_oc8_offset;

      // output transform
      int real_num = (output_channel - j * C8NUM) < C8NUM ? (output_channel - j * C8NUM) : C8NUM;
      // todo
      bool w_not_bound = out_w_index * OUPUT_UNIT + 1 < output_w;
      bool h_not_bound = out_h_index * OUPUT_UNIT + 1 < output_h;
      Conv3x3OutputUnit(src_ptr, bias_ptr, dst_ptr, h_not_bound, w_not_bound, output_w, real_num, conv_param);
    }
  }
}
#endif

// uint8 conv3x3
void AssignTmpBuffer(int ic, int input_channel, int input_width, int input_zp, int real_x_start, int real_x_end,
                     int real_y_start, int real_y_end, int src_plane_offset, int16_t *tmp_data,
                     const uint8_t *input_data) {
  // clear tmp buffer
  for (int i = 0; i < 16 * 8; i++) tmp_data[i] = input_zp;

  // get real input block with padding
  int src_ic8_offset = src_plane_offset + ic * C8NUM;
  for (int interval = real_y_start; interval < real_y_end; interval++) {
    int src_y_offset = src_ic8_offset + interval * input_width * input_channel + real_x_start * input_channel;
    int dst_y_offset = interval * 4 * C8NUM + real_x_start * C8NUM;
    for (int j = 0; j < (real_x_end - real_x_start); j++) {
      int src_x_offset = src_y_offset + j * input_channel;
      int dst_x_offset = dst_y_offset + j * C8NUM;
      int16_t *src_addr = (int16_t *)input_data + src_x_offset;
      int16_t *dst_addr = tmp_data + dst_x_offset;
      int remainder = (input_channel - ic * C8NUM) < C8NUM ? (input_channel - ic * C8NUM) : C8NUM;
      for (int k = 0; k < remainder; k++) {
        (dst_addr + k)[0] = (src_addr + k)[0];
      }
    }
  }
}

void Conv3x3InputUnit(int16_t *tmp_data, int16_t *trans_input_data, size_t step, int input_zp) {
#ifdef ENABLE_ARM
  int16x8_t zp = vdupq_n_s16(input_zp);

  int16x8_t d00 = vld1q_s16(tmp_data);
  d00 = vsubq_s16(d00, zp);
  int16x8_t d01 = vld1q_s16(tmp_data + 8);
  d01 = vsubq_s16(d01, zp);
  int16x8_t d02 = vld1q_s16(tmp_data + 2 * 8);
  d02 = vsubq_s16(d02, zp);
  int16x8_t d03 = vld1q_s16(tmp_data + 3 * 8);
  d03 = vsubq_s16(d03, zp);

  int16x8_t d10 = vld1q_s16(tmp_data + 4 * 8);
  d10 = vsubq_s16(d10, zp);
  int16x8_t d11 = vld1q_s16(tmp_data + 5 * 8);
  d11 = vsubq_s16(d11, zp);
  int16x8_t d12 = vld1q_s16(tmp_data + 6 * 8);
  d12 = vsubq_s16(d12, zp);
  int16x8_t d13 = vld1q_s16(tmp_data + 7 * 8);
  d13 = vsubq_s16(d13, zp);

  int16x8_t d20 = vld1q_s16(tmp_data + 8 * 8);
  d20 = vsubq_s16(d20, zp);
  int16x8_t d21 = vld1q_s16(tmp_data + 9 * 8);
  d21 = vsubq_s16(d21, zp);
  int16x8_t d22 = vld1q_s16(tmp_data + 10 * 8);
  d22 = vsubq_s16(d22, zp);
  int16x8_t d23 = vld1q_s16(tmp_data + 11 * 8);
  d23 = vsubq_s16(d23, zp);

  int16x8_t d30 = vld1q_s16(tmp_data + 12 * 8);
  d30 = vsubq_s16(d30, zp);
  int16x8_t d31 = vld1q_s16(tmp_data + 13 * 8);
  d31 = vsubq_s16(d31, zp);
  int16x8_t d32 = vld1q_s16(tmp_data + 14 * 8);
  d32 = vsubq_s16(d32, zp);
  int16x8_t d33 = vld1q_s16(tmp_data + 15 * 8);
  d33 = vsubq_s16(d33, zp);

  int16x8_t t00 = vsubq_s16(d00, d20);
  int16x8_t t01 = vsubq_s16(d01, d21);
  int16x8_t t02 = vsubq_s16(d02, d22);
  int16x8_t t03 = vsubq_s16(d03, d23);

  int16x8_t t10 = vaddq_s16(d10, d20);
  int16x8_t t11 = vaddq_s16(d11, d21);
  int16x8_t t12 = vaddq_s16(d12, d22);
  int16x8_t t13 = vaddq_s16(d13, d23);

  int16x8_t t20 = vsubq_s16(d20, d10);
  int16x8_t t21 = vsubq_s16(d21, d11);
  int16x8_t t22 = vsubq_s16(d22, d12);
  int16x8_t t23 = vsubq_s16(d23, d13);

  int16x8_t t30 = vsubq_s16(d10, d30);
  int16x8_t t31 = vsubq_s16(d11, d31);
  int16x8_t t32 = vsubq_s16(d12, d32);
  int16x8_t t33 = vsubq_s16(d13, d33);

  int16x8_t m00 = vsubq_s16(t00, t02);
  int16x8_t m01 = vaddq_s16(t01, t02);
  int16x8_t m02 = vsubq_s16(t02, t01);
  int16x8_t m03 = vsubq_s16(t01, t03);

  int16x8_t m10 = vsubq_s16(t10, t12);
  int16x8_t m11 = vaddq_s16(t11, t12);
  int16x8_t m12 = vsubq_s16(t12, t11);
  int16x8_t m13 = vsubq_s16(t11, t13);

  int16x8_t m20 = vsubq_s16(t20, t22);
  int16x8_t m21 = vaddq_s16(t21, t22);
  int16x8_t m22 = vsubq_s16(t22, t21);
  int16x8_t m23 = vsubq_s16(t21, t23);

  int16x8_t m30 = vsubq_s16(t30, t32);
  int16x8_t m31 = vaddq_s16(t31, t32);
  int16x8_t m32 = vsubq_s16(t32, t31);
  int16x8_t m33 = vsubq_s16(t31, t33);

  vst1q_s16(trans_input_data, m00);
  vst1q_s16(trans_input_data + step, m01);
  vst1q_s16(trans_input_data + 2 * step, m02);
  vst1q_s16(trans_input_data + 3 * step, m03);

  vst1q_s16(trans_input_data + 4 * step, m10);
  vst1q_s16(trans_input_data + 5 * step, m11);
  vst1q_s16(trans_input_data + 6 * step, m12);
  vst1q_s16(trans_input_data + 7 * step, m13);

  vst1q_s16(trans_input_data + 8 * step, m20);
  vst1q_s16(trans_input_data + 9 * step, m21);
  vst1q_s16(trans_input_data + 10 * step, m22);
  vst1q_s16(trans_input_data + 11 * step, m23);

  vst1q_s16(trans_input_data + 12 * step, m30);
  vst1q_s16(trans_input_data + 13 * step, m31);
  vst1q_s16(trans_input_data + 14 * step, m32);
  vst1q_s16(trans_input_data + 15 * step, m33);
#else
  for (int i = 0; i < C8NUM; i++) {
    int16_t *local_ptr = tmp_data + i;
    int16_t d00 = local_ptr[0] - input_zp;
    int16_t d01 = (local_ptr + C8NUM)[0] - input_zp;
    int16_t d02 = (local_ptr + 2 * C8NUM)[0] - input_zp;
    int16_t d03 = (local_ptr + 3 * C8NUM)[0] - input_zp;

    int16_t d10 = (local_ptr + 4 * C8NUM)[0] - input_zp;
    int16_t d11 = (local_ptr + 5 * C8NUM)[0] - input_zp;
    int16_t d12 = (local_ptr + 6 * C8NUM)[0] - input_zp;
    int16_t d13 = (local_ptr + 7 * C8NUM)[0] - input_zp;

    int16_t d20 = (local_ptr + 8 * C8NUM)[0] - input_zp;
    int16_t d21 = (local_ptr + 9 * C8NUM)[0] - input_zp;
    int16_t d22 = (local_ptr + 10 * C8NUM)[0] - input_zp;
    int16_t d23 = (local_ptr + 11 * C8NUM)[0] - input_zp;

    int16_t d30 = (local_ptr + 12 * C8NUM)[0] - input_zp;
    int16_t d31 = (local_ptr + 13 * C8NUM)[0] - input_zp;
    int16_t d32 = (local_ptr + 14 * C8NUM)[0] - input_zp;
    int16_t d33 = (local_ptr + 15 * C8NUM)[0] - input_zp;

    int16_t t00 = d00 - d20;
    int16_t t01 = d01 - d21;
    int16_t t02 = d02 - d22;
    int16_t t03 = d03 - d23;

    int16_t t10 = d10 + d20;
    int16_t t11 = d11 + d21;
    int16_t t12 = d12 + d22;
    int16_t t13 = d13 + d23;

    int16_t t20 = d20 - d10;
    int16_t t21 = d21 - d11;
    int16_t t22 = d22 - d12;
    int16_t t23 = d23 - d13;

    int16_t t30 = d10 - d30;
    int16_t t31 = d11 - d31;
    int16_t t32 = d12 - d32;
    int16_t t33 = d13 - d33;

    int16_t m00 = t00 - t02;
    int16_t m01 = t01 + t02;
    int16_t m02 = t02 - t01;
    int16_t m03 = t01 - t03;

    int16_t m10 = t10 - t12;
    int16_t m11 = t11 + t12;
    int16_t m12 = t12 - t11;
    int16_t m13 = t11 - t13;

    int16_t m20 = t20 - t22;
    int16_t m21 = t21 + t22;
    int16_t m22 = t22 - t21;
    int16_t m23 = t21 - t23;

    int16_t m30 = t30 - t32;
    int16_t m31 = t31 + t32;
    int16_t m32 = t32 - t31;
    int16_t m33 = t31 - t33;

    (trans_input_data + i)[0] = m00;
    (trans_input_data + i + step)[0] = m01;
    (trans_input_data + i + 2 * step)[0] = m02;
    (trans_input_data + i + 3 * step)[0] = m03;

    (trans_input_data + i + 4 * step)[0] = m10;
    (trans_input_data + i + 5 * step)[0] = m11;
    (trans_input_data + i + 6 * step)[0] = m12;
    (trans_input_data + i + 7 * step)[0] = m13;

    (trans_input_data + i + 8 * step)[0] = m20;
    (trans_input_data + i + 9 * step)[0] = m21;
    (trans_input_data + i + 10 * step)[0] = m22;
    (trans_input_data + i + 11 * step)[0] = m23;

    (trans_input_data + i + 12 * step)[0] = m30;
    (trans_input_data + i + 13 * step)[0] = m31;
    (trans_input_data + i + 14 * step)[0] = m32;
    (trans_input_data + i + 15 * step)[0] = m33;
  }
#endif
}

void Conv3x3InputTransform(const uint8_t *input_data, int16_t *trans_input, int16_t *tmp_data, int start_index,
                           int real_cal_num, int out_w_block, ConvParameter *conv_param) {
  // input data format : nhwc
  int input_channel = conv_param->input_channel_;
  int input_width = conv_param->input_w_;
  int input_height = conv_param->input_h_;
  int pad_w = conv_param->pad_w_;
  int pad_h = conv_param->pad_h_;
  QuantArg *quant_arg = conv_param->quant_arg_;
  int input_zp = quant_arg->input_zero_point_[0];
  int ic8 = UP_DIV(input_channel, C8NUM);

  for (int cal_id = 0; cal_id < real_cal_num; cal_id++) {
    int x_id = start_index + cal_id;
    int origin_x = (x_id % out_w_block) * OUPUT_UNIT - pad_w;
    int origin_y = (x_id / out_w_block) * OUPUT_UNIT - pad_h;
    int real_x_start = origin_x > 0 ? 0 : -origin_x;
    int real_x_end = (origin_x + 4) < input_width ? 4 : (input_width - origin_x);
    int real_y_start = origin_y > 0 ? 0 : -origin_y;
    int real_y_end = (origin_y + 4) < input_height ? 4 : (input_height - origin_y);

    int src_plane_offset = input_channel * (origin_y * input_width + origin_x);
    int dst_plane_offset = cal_id * C8NUM;
    for (int ic = 0; ic < ic8; ic++) {
      // copy data from origin input to tmp buffer
      AssignTmpBuffer(ic, input_channel, input_width, input_zp, real_x_start, real_x_end, real_y_start, real_y_end,
                      src_plane_offset, tmp_data, input_data);

      // input transform
      int dst_ic8_offset = dst_plane_offset + ic * 8 * C8NUM;
      size_t dst_step = ic8 * C8NUM * 8;
      int16_t *trans_input_ptr = trans_input + dst_ic8_offset;
      Conv3x3InputUnit(tmp_data, trans_input_ptr, dst_step, input_zp);
    }
  }
}

void Conv3x3FilterTransform(const int16_t *weight_data, int16_t *trans_weight, int iC8, int output_channel,
                            int kernel_plane) {
  int dst_step = iC8 * C8NUM * 4;
  for (int o = 0; o < output_channel; o++) {
    int oc4_block_num = o / C4NUM;
    int oc4_block_rem = o % C4NUM;
    int src_oc_offset = o * iC8 * C8NUM * kernel_plane;
    int dst_oc_offset = oc4_block_num * C4NUM * iC8 * C8NUM * 16 + oc4_block_rem;
    for (int i = 0; i < iC8; i++) {
      auto src_ic8_ptr = weight_data + src_oc_offset + i * kernel_plane * C8NUM;
      auto dst_ic8_ptr = trans_weight + dst_oc_offset + i * 4 * C8NUM;
#ifdef ENABLE_ARM
      int16x8_t g00 = vld1q_s16(src_ic8_ptr);
      int16x8_t g01 = vld1q_s16(src_ic8_ptr + 8);
      int16x8_t g02 = vld1q_s16(src_ic8_ptr + 2 * 8);
      int16x8_t g10 = vld1q_s16(src_ic8_ptr + 3 * 8);
      int16x8_t g11 = vld1q_s16(src_ic8_ptr + 4 * 8);
      int16x8_t g12 = vld1q_s16(src_ic8_ptr + 5 * 8);
      int16x8_t g20 = vld1q_s16(src_ic8_ptr + 6 * 8);
      int16x8_t g21 = vld1q_s16(src_ic8_ptr + 7 * 8);
      int16x8_t g22 = vld1q_s16(src_ic8_ptr + 8 * 8);

      int16x8_t dst00 = vmulq_n_s16(g00, 2);
      int16x8_t dst01 = vmulq_n_s16(g01, 2);
      int16x8_t dst02 = vmulq_n_s16(g02, 2);

      int16x8_t dst10 = vaddq_s16(g00, g10);
      dst10 = vaddq_s16(dst10, g20);
      int16x8_t dst11 = vaddq_s16(g01, g11);
      dst11 = vaddq_s16(dst11, g21);
      int16x8_t dst12 = vaddq_s16(g02, g12);
      dst12 = vaddq_s16(dst12, g22);

      int16x8_t dst20 = vsubq_s16(g00, g10);
      dst20 = vaddq_s16(dst20, g20);
      int16x8_t dst21 = vsubq_s16(g01, g11);
      dst21 = vaddq_s16(dst21, g21);
      int16x8_t dst22 = vsubq_s16(g02, g12);
      dst22 = vaddq_s16(dst22, g22);

      int16x8_t dst30 = vmulq_n_s16(g20, 2);
      int16x8_t dst31 = vmulq_n_s16(g21, 2);
      int16x8_t dst32 = vmulq_n_s16(g22, 2);

      int16x8_t m00 = vmulq_n_s16(dst00, 2);
      int16x8_t m01 = vaddq_s16(dst00, dst01);
      m01 = vaddq_s16(m01, dst02);
      int16x8_t m02 = vsubq_s16(dst00, dst01);
      m02 = vaddq_s16(m02, dst02);
      int16x8_t m03 = vmulq_n_s16(dst02, 2);

      int16x8_t m10 = vmulq_n_s16(dst10, 2);
      int16x8_t m11 = vaddq_s16(dst10, dst11);
      m11 = vaddq_s16(m11, dst12);
      int16x8_t m12 = vsubq_s16(dst10, dst11);
      m12 = vaddq_s16(m12, dst12);
      int16x8_t m13 = vmulq_n_s16(dst12, 2);

      int16x8_t m20 = vmulq_n_s16(dst20, 2);
      int16x8_t m21 = vaddq_s16(dst20, dst21);
      m21 = vaddq_s16(m21, dst22);
      int16x8_t m22 = vsubq_s16(dst20, dst21);
      m22 = vaddq_s16(m22, dst22);
      int16x8_t m23 = vmulq_n_s16(dst22, 2);

      int16x8_t m30 = vmulq_n_s16(dst30, 2);
      int16x8_t m31 = vaddq_s16(dst30, dst31);
      m31 = vaddq_s16(m31, dst32);
      int16x8_t m32 = vsubq_s16(dst30, dst31);
      m32 = vaddq_s16(m32, dst32);
      int16x8_t m33 = vmulq_n_s16(dst32, 2);

      dst_ic8_ptr[0] = m00[0];
      dst_ic8_ptr[4] = m00[1];
      dst_ic8_ptr[8] = m00[2];
      dst_ic8_ptr[12] = m00[3];
      dst_ic8_ptr[16] = m00[4];
      dst_ic8_ptr[20] = m00[5];
      dst_ic8_ptr[24] = m00[6];
      dst_ic8_ptr[28] = m00[7];

      dst_ic8_ptr[0 + dst_step] = m01[0];
      dst_ic8_ptr[4 + dst_step] = m01[1];
      dst_ic8_ptr[8 + dst_step] = m01[2];
      dst_ic8_ptr[12 + dst_step] = m01[3];
      dst_ic8_ptr[16 + dst_step] = m01[4];
      dst_ic8_ptr[20 + dst_step] = m01[5];
      dst_ic8_ptr[24 + dst_step] = m01[6];
      dst_ic8_ptr[28 + dst_step] = m01[7];

      dst_ic8_ptr[0 + 2 * dst_step] = m02[0];
      dst_ic8_ptr[4 + 2 * dst_step] = m02[1];
      dst_ic8_ptr[8 + 2 * dst_step] = m02[2];
      dst_ic8_ptr[12 + 2 * dst_step] = m02[3];
      dst_ic8_ptr[16 + 2 * dst_step] = m02[4];
      dst_ic8_ptr[20 + 2 * dst_step] = m02[5];
      dst_ic8_ptr[24 + 2 * dst_step] = m02[6];
      dst_ic8_ptr[28 + 2 * dst_step] = m02[7];

      dst_ic8_ptr[0 + 3 * dst_step] = m03[0];
      dst_ic8_ptr[4 + 3 * dst_step] = m03[1];
      dst_ic8_ptr[8 + 3 * dst_step] = m03[2];
      dst_ic8_ptr[12 + 3 * dst_step] = m03[3];
      dst_ic8_ptr[16 + 3 * dst_step] = m03[4];
      dst_ic8_ptr[20 + 3 * dst_step] = m03[5];
      dst_ic8_ptr[24 + 3 * dst_step] = m03[6];
      dst_ic8_ptr[28 + 3 * dst_step] = m03[7];

      dst_ic8_ptr[0 + 4 * dst_step] = m10[0];
      dst_ic8_ptr[4 + 4 * dst_step] = m10[1];
      dst_ic8_ptr[8 + 4 * dst_step] = m10[2];
      dst_ic8_ptr[12 + 4 * dst_step] = m10[3];
      dst_ic8_ptr[16 + 4 * dst_step] = m10[4];
      dst_ic8_ptr[20 + 4 * dst_step] = m10[5];
      dst_ic8_ptr[24 + 4 * dst_step] = m10[6];
      dst_ic8_ptr[28 + 4 * dst_step] = m10[7];

      dst_ic8_ptr[0 + 5 * dst_step] = m11[0];
      dst_ic8_ptr[4 + 5 * dst_step] = m11[1];
      dst_ic8_ptr[8 + 5 * dst_step] = m11[2];
      dst_ic8_ptr[12 + 5 * dst_step] = m11[3];
      dst_ic8_ptr[16 + 5 * dst_step] = m11[4];
      dst_ic8_ptr[20 + 5 * dst_step] = m11[5];
      dst_ic8_ptr[24 + 5 * dst_step] = m11[6];
      dst_ic8_ptr[28 + 5 * dst_step] = m11[7];

      dst_ic8_ptr[0 + 6 * dst_step] = m12[0];
      dst_ic8_ptr[4 + 6 * dst_step] = m12[1];
      dst_ic8_ptr[8 + 6 * dst_step] = m12[2];
      dst_ic8_ptr[12 + 6 * dst_step] = m12[3];
      dst_ic8_ptr[16 + 6 * dst_step] = m12[4];
      dst_ic8_ptr[20 + 6 * dst_step] = m12[5];
      dst_ic8_ptr[24 + 6 * dst_step] = m12[6];
      dst_ic8_ptr[28 + 6 * dst_step] = m12[7];

      dst_ic8_ptr[0 + 7 * dst_step] = m13[0];
      dst_ic8_ptr[4 + 7 * dst_step] = m13[1];
      dst_ic8_ptr[8 + 7 * dst_step] = m13[2];
      dst_ic8_ptr[12 + 7 * dst_step] = m13[3];
      dst_ic8_ptr[16 + 7 * dst_step] = m13[4];
      dst_ic8_ptr[20 + 7 * dst_step] = m13[5];
      dst_ic8_ptr[24 + 7 * dst_step] = m13[6];
      dst_ic8_ptr[28 + 7 * dst_step] = m13[7];

      dst_ic8_ptr[0 + 8 * dst_step] = m20[0];
      dst_ic8_ptr[4 + 8 * dst_step] = m20[1];
      dst_ic8_ptr[8 + 8 * dst_step] = m20[2];
      dst_ic8_ptr[12 + 8 * dst_step] = m20[3];
      dst_ic8_ptr[16 + 8 * dst_step] = m20[4];
      dst_ic8_ptr[20 + 8 * dst_step] = m20[5];
      dst_ic8_ptr[24 + 8 * dst_step] = m20[6];
      dst_ic8_ptr[28 + 8 * dst_step] = m20[7];

      dst_ic8_ptr[0 + 9 * dst_step] = m21[0];
      dst_ic8_ptr[4 + 9 * dst_step] = m21[1];
      dst_ic8_ptr[8 + 9 * dst_step] = m21[2];
      dst_ic8_ptr[12 + 9 * dst_step] = m21[3];
      dst_ic8_ptr[16 + 9 * dst_step] = m21[4];
      dst_ic8_ptr[20 + 9 * dst_step] = m21[5];
      dst_ic8_ptr[24 + 9 * dst_step] = m21[6];
      dst_ic8_ptr[28 + 9 * dst_step] = m21[7];

      dst_ic8_ptr[0 + 10 * dst_step] = m22[0];
      dst_ic8_ptr[4 + 10 * dst_step] = m22[1];
      dst_ic8_ptr[8 + 10 * dst_step] = m22[2];
      dst_ic8_ptr[12 + 10 * dst_step] = m22[3];
      dst_ic8_ptr[16 + 10 * dst_step] = m22[4];
      dst_ic8_ptr[20 + 10 * dst_step] = m22[5];
      dst_ic8_ptr[24 + 10 * dst_step] = m22[6];
      dst_ic8_ptr[28 + 10 * dst_step] = m22[7];

      dst_ic8_ptr[0 + 11 * dst_step] = m23[0];
      dst_ic8_ptr[4 + 11 * dst_step] = m23[1];
      dst_ic8_ptr[8 + 11 * dst_step] = m23[2];
      dst_ic8_ptr[12 + 11 * dst_step] = m23[3];
      dst_ic8_ptr[16 + 11 * dst_step] = m23[4];
      dst_ic8_ptr[20 + 11 * dst_step] = m23[5];
      dst_ic8_ptr[24 + 11 * dst_step] = m23[6];
      dst_ic8_ptr[28 + 11 * dst_step] = m23[7];

      dst_ic8_ptr[0 + 12 * dst_step] = m30[0];
      dst_ic8_ptr[4 + 12 * dst_step] = m30[1];
      dst_ic8_ptr[8 + 12 * dst_step] = m30[2];
      dst_ic8_ptr[12 + 12 * dst_step] = m30[3];
      dst_ic8_ptr[16 + 12 * dst_step] = m30[4];
      dst_ic8_ptr[20 + 12 * dst_step] = m30[5];
      dst_ic8_ptr[24 + 12 * dst_step] = m30[6];
      dst_ic8_ptr[28 + 12 * dst_step] = m30[7];

      dst_ic8_ptr[0 + 13 * dst_step] = m31[0];
      dst_ic8_ptr[4 + 13 * dst_step] = m31[1];
      dst_ic8_ptr[8 + 13 * dst_step] = m31[2];
      dst_ic8_ptr[12 + 13 * dst_step] = m31[3];
      dst_ic8_ptr[16 + 13 * dst_step] = m31[4];
      dst_ic8_ptr[20 + 13 * dst_step] = m31[5];
      dst_ic8_ptr[24 + 13 * dst_step] = m31[6];
      dst_ic8_ptr[28 + 13 * dst_step] = m31[7];

      dst_ic8_ptr[0 + 14 * dst_step] = m32[0];
      dst_ic8_ptr[4 + 14 * dst_step] = m32[1];
      dst_ic8_ptr[8 + 14 * dst_step] = m32[2];
      dst_ic8_ptr[12 + 14 * dst_step] = m32[3];
      dst_ic8_ptr[16 + 14 * dst_step] = m32[4];
      dst_ic8_ptr[20 + 14 * dst_step] = m32[5];
      dst_ic8_ptr[24 + 14 * dst_step] = m32[6];
      dst_ic8_ptr[28 + 14 * dst_step] = m32[7];

      dst_ic8_ptr[0 + 15 * dst_step] = m33[0];
      dst_ic8_ptr[4 + 15 * dst_step] = m33[1];
      dst_ic8_ptr[8 + 15 * dst_step] = m33[2];
      dst_ic8_ptr[12 + 15 * dst_step] = m33[3];
      dst_ic8_ptr[16 + 15 * dst_step] = m33[4];
      dst_ic8_ptr[20 + 15 * dst_step] = m33[5];
      dst_ic8_ptr[24 + 15 * dst_step] = m33[6];
      dst_ic8_ptr[28 + 15 * dst_step] = m33[7];
#else
      for (int j = 0; j < C8NUM; j++) {
        auto local_ptr = src_ic8_ptr + j;
        int16_t dst00 = local_ptr[0] * 2;
        int16_t dst01 = (local_ptr + 8)[0] * 2;
        int16_t dst02 = (local_ptr + 16)[0] * 2;

        int16_t dst10 = local_ptr[0] + (local_ptr + 24)[0] + (local_ptr + 48)[0];
        int16_t dst11 = (local_ptr + 8)[0] + (local_ptr + 32)[0] + (local_ptr + 56)[0];
        int16_t dst12 = (local_ptr + 16)[0] + (local_ptr + 40)[0] + (local_ptr + 64)[0];

        int16_t dst20 = local_ptr[0] - (local_ptr + 24)[0] + (local_ptr + 48)[0];
        int16_t dst21 = (local_ptr + 8)[0] - (local_ptr + 32)[0] + (local_ptr + 56)[0];
        int16_t dst22 = (local_ptr + 16)[0] - (local_ptr + 40)[0] + (local_ptr + 64)[0];

        int16_t dst30 = (local_ptr + 48)[0] * 2;
        int16_t dst31 = (local_ptr + 56)[0] * 2;
        int16_t dst32 = (local_ptr + 64)[0] * 2;

        int16_t m00 = dst00 * 2;
        int16_t m01 = dst00 + dst01 + dst02;
        int16_t m02 = dst00 - dst01 + dst02;
        int16_t m03 = dst02 * 2;

        int16_t m10 = dst10 * 2;
        int16_t m11 = dst10 + dst11 + dst12;
        int16_t m12 = dst10 - dst11 + dst12;
        int16_t m13 = dst12 * 2;

        int16_t m20 = dst20 * 2;
        int16_t m21 = dst20 + dst21 + dst22;
        int16_t m22 = dst20 - dst21 + dst22;
        int16_t m23 = dst22 * 2;

        int16_t m30 = dst30 * 2;
        int16_t m31 = dst30 + dst31 + dst32;
        int16_t m32 = dst30 - dst31 + dst32;
        int16_t m33 = dst32 * 2;

        *(dst_ic8_ptr + j * 4) = m00;
        *(dst_ic8_ptr + j * 4 + dst_step) = m01;
        *(dst_ic8_ptr + j * 4 + 2 * dst_step) = m02;
        *(dst_ic8_ptr + j * 4 + 3 * dst_step) = m03;

        *(dst_ic8_ptr + j * 4 + 4 * dst_step) = m10;
        *(dst_ic8_ptr + j * 4 + 5 * dst_step) = m11;
        *(dst_ic8_ptr + j * 4 + 6 * dst_step) = m12;
        *(dst_ic8_ptr + j * 4 + 7 * dst_step) = m13;

        *(dst_ic8_ptr + j * 4 + 8 * dst_step) = m20;
        *(dst_ic8_ptr + j * 4 + 9 * dst_step) = m21;
        *(dst_ic8_ptr + j * 4 + 10 * dst_step) = m22;
        *(dst_ic8_ptr + j * 4 + 11 * dst_step) = m23;

        *(dst_ic8_ptr + j * 4 + 12 * dst_step) = m30;
        *(dst_ic8_ptr + j * 4 + 13 * dst_step) = m31;
        *(dst_ic8_ptr + j * 4 + 14 * dst_step) = m32;
        *(dst_ic8_ptr + j * 4 + 15 * dst_step) = m33;
      }
#endif
    }
  }
}

void Conv3x3OutputUnit(const int32_t *gemm_out, const int32_t *bias_data, uint8_t *output_data, bool h_not_bound,
                       bool w_not_bound, int output_w, int real_num, ConvParameter *conv_param) {
  int left_shift = conv_param->quant_arg_->left_shift_;
  int right_shift = conv_param->quant_arg_->right_shift_;
  int quant_multiplier = conv_param->quant_arg_->quant_multiplier_;
  int output_zp = conv_param->quant_arg_->output_zero_point_[0];
  int out_min = conv_param->quant_arg_->out_act_min_;
  int out_max = conv_param->quant_arg_->out_act_max_;
  int new_output_channel = UP_DIV(conv_param->output_channel_, C4NUM) * C4NUM;

#ifdef ENABLE_ARM
  int32x4_t bias_ptr = vld1q_s32(bias_data);

  int32x4_t s00 = vld1q_s32(gemm_out);
  int32x4_t s01 = vld1q_s32(gemm_out + 4);
  int32x4_t s02 = vld1q_s32(gemm_out + 8);
  int32x4_t s03 = vld1q_s32(gemm_out + 12);

  int32x4_t s10 = vld1q_s32(gemm_out + 16);
  int32x4_t s11 = vld1q_s32(gemm_out + 20);
  int32x4_t s12 = vld1q_s32(gemm_out + 24);
  int32x4_t s13 = vld1q_s32(gemm_out + 28);

  int32x4_t s20 = vld1q_s32(gemm_out + 32);
  int32x4_t s21 = vld1q_s32(gemm_out + 36);
  int32x4_t s22 = vld1q_s32(gemm_out + 40);
  int32x4_t s23 = vld1q_s32(gemm_out + 44);

  int32x4_t s30 = vld1q_s32(gemm_out + 48);
  int32x4_t s31 = vld1q_s32(gemm_out + 52);
  int32x4_t s32 = vld1q_s32(gemm_out + 56);
  int32x4_t s33 = vld1q_s32(gemm_out + 60);

  int32x4_t t00 = vaddq_s32(s00, s10);
  t00 = vaddq_s32(t00, s20);
  t00 = vshrq_n_s32(t00, 1);

  int32x4_t t01 = vaddq_s32(s01, s11);
  t01 = vaddq_s32(t01, s21);
  t01 = vshrq_n_s32(t01, 1);

  int32x4_t t02 = vaddq_s32(s02, s12);
  t02 = vaddq_s32(t02, s22);
  t02 = vshrq_n_s32(t02, 1);

  int32x4_t t03 = vaddq_s32(s03, s13);
  t03 = vaddq_s32(t03, s23);
  t03 = vshrq_n_s32(t03, 1);

  int32x4_t t10 = vsubq_s32(s10, s20);
  t10 = vsubq_s32(t10, s30);
  t10 = vshrq_n_s32(t10, 1);

  int32x4_t t11 = vsubq_s32(s11, s21);
  t11 = vsubq_s32(t11, s31);
  t11 = vshrq_n_s32(t11, 1);

  int32x4_t t12 = vsubq_s32(s12, s22);
  t12 = vsubq_s32(t12, s32);
  t12 = vshrq_n_s32(t12, 1);

  int32x4_t t13 = vsubq_s32(s13, s23);
  t13 = vsubq_s32(t13, s33);
  t13 = vshrq_n_s32(t13, 1);

  int32x4_t d00 = vaddq_s32(t00, t01);
  d00 = vaddq_s32(d00, t02);
  d00 = vshrq_n_s32(d00, 1);
  d00 = vaddq_s32(d00, bias_ptr);

  int32x4_t d01 = vaddq_s32(t01, t02);
  d01 = vaddq_s32(d01, t03);
  d01 = vshrq_n_s32(d01, 1);
  d01 = vaddq_s32(d01, bias_ptr);

  int32x4_t d10 = vaddq_s32(t10, t11);
  d10 = vaddq_s32(d10, t12);
  d10 = vshrq_n_s32(d10, 1);
  d10 = vaddq_s32(d10, bias_ptr);

  int32x4_t d11 = vaddq_s32(t11, t12);
  d11 = vaddq_s32(d11, t13);
  d11 = vshrq_n_s32(d11, 1);
  d11 = vaddq_s32(d11, bias_ptr);

  int32x4_t out_multiplier = vdupq_n_s32(quant_multiplier);
  int32x4_t out_zp = vdupq_n_s32(output_zp);
  int32x4_t output_min = vdupq_n_s32(out_min);
  int32x4_t output_max = vdupq_n_s32(out_max);
  int32x4_t ls = vdupq_n_s32(left_shift);
  int32x4_t rs = vdupq_n_s32(right_shift);

  d00 = vqshlq_s32(d00, ls);
  d00 = vqrdmulhq_s32(d00, out_multiplier);
  d00 = vqrshlq_s32(d00, rs);
  d00 = vaddq_s32(d00, out_zp);
  d00 = vmaxq_s32(d00, output_min);
  d00 = vminq_s32(d00, output_max);

  d01 = vqshlq_s32(d01, ls);
  d01 = vqrdmulhq_s32(d01, out_multiplier);
  d01 = vqrshlq_s32(d01, rs);
  d01 = vaddq_s32(d01, out_zp);
  d01 = vmaxq_s32(d01, output_min);
  d01 = vminq_s32(d01, output_max);

  d10 = vqshlq_s32(d10, ls);
  d10 = vqrdmulhq_s32(d10, out_multiplier);
  d10 = vqrshlq_s32(d10, rs);
  d10 = vaddq_s32(d10, out_zp);
  d10 = vmaxq_s32(d10, output_min);
  d10 = vminq_s32(d10, output_max);

  d11 = vqshlq_s32(d11, ls);
  d11 = vqrdmulhq_s32(d11, out_multiplier);
  d11 = vqrshlq_s32(d11, rs);
  d11 = vaddq_s32(d11, out_zp);
  d11 = vmaxq_s32(d11, output_min);
  d11 = vminq_s32(d11, output_max);

  (output_data)[0] = (uint8_t)d00[0];
  (output_data + 1)[0] = (uint8_t)d00[1];
  (output_data + 2)[0] = (uint8_t)d00[2];
  (output_data + 3)[0] = (uint8_t)d00[3];

  if (w_not_bound) {
    *(output_data + new_output_channel) = (uint8_t)d01[0];
    *(output_data + new_output_channel + 1) = (uint8_t)d01[1];
    *(output_data + new_output_channel + 2) = (uint8_t)d01[2];
    *(output_data + new_output_channel + 3) = (uint8_t)d01[3];
  }
  if (h_not_bound) {
    *(output_data + output_w * new_output_channel) = (uint8_t)d10[0];
    *(output_data + output_w * new_output_channel + 1) = (uint8_t)d10[1];
    *(output_data + output_w * new_output_channel + 2) = (uint8_t)d10[2];
    *(output_data + output_w * new_output_channel + 3) = (uint8_t)d10[3];
    if (w_not_bound) {
      *(output_data + output_w * new_output_channel + new_output_channel) = (uint8_t)d11[0];
      *(output_data + output_w * new_output_channel + new_output_channel + 1) = (uint8_t)d11[1];
      *(output_data + output_w * new_output_channel + new_output_channel + 2) = (uint8_t)d11[2];
      *(output_data + output_w * new_output_channel + new_output_channel + 3) = (uint8_t)d11[3];
    }
  }
#else
  for (int i = 0; i < C4NUM; i++) {
    const int32_t *local_ptr = gemm_out + i;
    const int32_t *bias_ptr = bias_data + i;

    int32_t s00 = local_ptr[0];
    int32_t s01 = (local_ptr + 4)[0];
    int32_t s02 = (local_ptr + 8)[0];
    int32_t s03 = (local_ptr + 12)[0];

    int32_t s10 = (local_ptr + 16)[0];
    int32_t s11 = (local_ptr + 20)[0];
    int32_t s12 = (local_ptr + 24)[0];
    int32_t s13 = (local_ptr + 28)[0];

    int32_t s20 = (local_ptr + 32)[0];
    int32_t s21 = (local_ptr + 36)[0];
    int32_t s22 = (local_ptr + 40)[0];
    int32_t s23 = (local_ptr + 44)[0];

    int32_t s30 = (local_ptr + 48)[0];
    int32_t s31 = (local_ptr + 52)[0];
    int32_t s32 = (local_ptr + 56)[0];
    int32_t s33 = (local_ptr + 60)[0];

    int32_t t00 = (s00 + s10 + s20) / 2;
    int32_t t01 = (s01 + s11 + s21) / 2;
    int32_t t02 = (s02 + s12 + s22) / 2;
    int32_t t03 = (s03 + s13 + s23) / 2;

    int32_t t10 = (s10 - s20 - s30) / 2;
    int32_t t11 = (s11 - s21 - s31) / 2;
    int32_t t12 = (s12 - s22 - s32) / 2;
    int32_t t13 = (s13 - s23 - s33) / 2;

    int32_t d00 = (t00 + t01 + t02) / 2 + bias_ptr[0];
    int32_t d01 = (t01 - t02 - t03) / 2 + bias_ptr[0];

    int32_t d10 = (t10 + t11 + t12) / 2 + bias_ptr[0];
    int32_t d11 = (t11 - t12 - t13) / 2 + bias_ptr[0];

    d00 = RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(d00 * (1 << (unsigned int)left_shift), quant_multiplier), -right_shift);
    d00 += output_zp;
    d00 = d00 > out_min ? d00 : out_min;
    d00 = d00 < out_max ? d00 : out_max;

    d01 = RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(d01 * (1 << (unsigned int)left_shift), quant_multiplier), -right_shift);
    d01 += output_zp;
    d01 = d01 > out_min ? d01 : out_min;
    d01 = d01 < out_max ? d01 : out_max;

    d10 = RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(d10 * (1 << (unsigned int)left_shift), quant_multiplier), -right_shift);
    d10 += output_zp;
    d10 = d10 > out_min ? d10 : out_min;
    d10 = d10 < out_max ? d10 : out_max;

    d11 = RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(d11 * (1 << (unsigned int)left_shift), quant_multiplier), -right_shift);
    d11 += output_zp;
    d11 = d11 > out_min ? d11 : out_min;
    d11 = d11 < out_max ? d11 : out_max;

    (output_data + i)[0] = (uint8_t)d00;
    if (w_not_bound) {
      (output_data + i + new_output_channel)[0] = (uint8_t)d01;
    }
    if (h_not_bound) {
      (output_data + i + output_w * new_output_channel)[0] = (uint8_t)d10;
      if (w_not_bound) {
        (output_data + i + output_w * new_output_channel + new_output_channel)[0] = (uint8_t)d11;
      }
    }
  }
#endif
}

void Conv3x3OutputTransform(const int32_t *gemm_out, uint8_t *out_data, const int32_t *bias_data, int start_index,
                            int real_cal_num, int out_w_block, ConvParameter *conv_param) {
  int output_channel = conv_param->output_channel_;
  int output_w = conv_param->output_w_;
  int output_h = conv_param->output_h_;
  int oc4 = UP_DIV(output_channel, C4NUM);

  for (int i = 0; i < real_cal_num; i++) {
    int out_w_index = (start_index + i) % out_w_block;
    int out_h_index = (start_index + i) / out_w_block;
    int src_tile_offset = i * oc4 * C4NUM * 16;
    int dst_tile_offset = output_channel * (out_w_index * OUPUT_UNIT + out_h_index * OUPUT_UNIT * output_w);

    for (int j = 0; j < oc4; j++) {
      int src_oc4_offset = src_tile_offset + j * 16 * C4NUM;
      int dst_oc4_offset = dst_tile_offset + j * C4NUM;
      const int32_t *src_ptr = gemm_out + src_oc4_offset;
      const int32_t *bias_ptr = bias_data + j * C4NUM;
      uint8_t *dst_ptr = out_data + dst_oc4_offset;

      // output transform
      int real_num = (output_channel - j * C4NUM) < C4NUM ? (output_channel - j * C4NUM) : C4NUM;
      bool w_not_bound = out_w_index * OUPUT_UNIT + 1 < output_w;
      bool h_not_bound = out_h_index * OUPUT_UNIT + 1 < output_h;
      Conv3x3OutputUnit(src_ptr, bias_ptr, dst_ptr, h_not_bound, w_not_bound, output_w, real_num, conv_param);
    }
  }
}
}  // namespace mindspore::kernel
