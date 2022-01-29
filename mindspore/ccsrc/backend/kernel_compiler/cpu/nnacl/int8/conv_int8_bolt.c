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
#ifdef ENABLE_ARM64

#include "nnacl/int8/conv_int8_bolt.h"
#include "src/runtime/kernel/arm/int8/opt_op_handler.h"

void MatmulDpInt8Bolt(const int8_t *a, const int8_t *b, int8_t *dst, int row8, int col8, int deep4, const int *a_sums,
                      const int *bias, int act_min, int act_max, int out_zp, const int *multiplier,
                      const int *left_shift, const int *right_shift, int row, int col, int stride, size_t peroc);

void PrepareInputOffsets(int *offsets, const ConvParameter *cp, size_t output_tile_size, size_t tiled_output_size) {
  const size_t input_channels = cp->input_channel_;
  const size_t batch_size = cp->input_batch_;
  const size_t input_height = cp->input_h_;
  const size_t input_width = cp->input_w_;
  const size_t output_height = cp->output_h_;
  const size_t output_width = cp->output_w_;
  const size_t kernel_height = cp->kernel_h_;
  const size_t kernel_width = cp->kernel_w_;
  const size_t stride_height = cp->stride_h_;
  const size_t stride_width = cp->stride_w_;
  const size_t dilation_height = cp->dilation_h_;
  const size_t dilation_width = cp->dilation_w_;
  const size_t input_padding_top = cp->pad_u_;
  const size_t input_padding_left = cp->pad_l_;

  const size_t output_size = output_height * output_width;
  const size_t kernel_size = kernel_height * kernel_width;

  for (size_t image = 0; image < batch_size; image++) {
    for (size_t output_tile_start = 0; output_tile_start < tiled_output_size; output_tile_start += output_tile_size) {
      for (size_t output_tile_offset = 0; output_tile_offset < output_tile_size; output_tile_offset++) {
        const size_t tiled_output_index = output_tile_start + output_tile_offset;
        const size_t output_index = MSMIN(tiled_output_index, output_size - 1);

        const size_t output_y = output_index / output_width;
        const size_t output_x = output_index % output_width;

        for (size_t kernel_y = 0; kernel_y < kernel_height; kernel_y++) {
          const size_t input_y = output_y * stride_height + kernel_y * dilation_height - input_padding_top;
          if (input_y < input_height) {
            for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
              const size_t input_x = output_x * stride_width + kernel_x * dilation_width - input_padding_left;

              const size_t index = image * tiled_output_size * kernel_size + output_tile_start * kernel_size +
                                   (kernel_y * kernel_width + kernel_x) * output_tile_size + output_tile_offset;

              if (input_x < input_width) {
                offsets[index] = ((image * input_height + input_y) * input_width + input_x) * input_channels;
              } else {
                offsets[index] = INPUT_ZERO_OFFSET;
              }
            }
          } else {
            for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
              const size_t index = image * tiled_output_size * kernel_size + output_tile_start * kernel_size +
                                   (kernel_y * kernel_width + kernel_x) * output_tile_size + output_tile_offset;

              offsets[index] = INPUT_ZERO_OFFSET;
            }
          }
        }
      }
    }
  }
}

void Im2ColOneTilePt(const int8_t *input, const int32_t *input_offsets, const int8_t *zero_buffer, int8_t *packed_input,
                     int32_t *input_sum, int kernel_plane, int input_channels, int32_t filter_zp) {
  int8_t *pi = packed_input;
  const int32_t *ib = input_offsets;
  int32x4_t sum0 = vdupq_n_s32(0);
  int32x4_t sum1 = vdupq_n_s32(0);

  for (size_t j = 0; j < kernel_plane; j++) {
    const int off0 = *ib++;
    const int off1 = *ib++;
    const int off2 = *ib++;
    const int off3 = *ib++;
    const int off4 = *ib++;
    const int off5 = *ib++;
    const int off6 = *ib++;
    const int off7 = *ib++;

    const int8_t *i0 = off0 == INPUT_ZERO_OFFSET ? zero_buffer : input + off0;
    const int8_t *i1 = off1 == INPUT_ZERO_OFFSET ? zero_buffer : input + off1;
    const int8_t *i2 = off2 == INPUT_ZERO_OFFSET ? zero_buffer : input + off2;
    const int8_t *i3 = off3 == INPUT_ZERO_OFFSET ? zero_buffer : input + off3;
    const int8_t *i4 = off4 == INPUT_ZERO_OFFSET ? zero_buffer : input + off4;
    const int8_t *i5 = off5 == INPUT_ZERO_OFFSET ? zero_buffer : input + off5;
    const int8_t *i6 = off6 == INPUT_ZERO_OFFSET ? zero_buffer : input + off6;
    const int8_t *i7 = off7 == INPUT_ZERO_OFFSET ? zero_buffer : input + off7;

    for (size_t k = 0; k < input_channels / C8NUM; k++) {
      const int8x8_t i0d = vld1_s8(i0);
      i0 += C8NUM;
      const int8x8_t i1d = vld1_s8(i1);
      i1 += C8NUM;
      const int8x8_t i2d = vld1_s8(i2);
      i2 += C8NUM;
      const int8x8_t i3d = vld1_s8(i3);
      i3 += C8NUM;
      const int8x8_t i4d = vld1_s8(i4);
      i4 += C8NUM;
      const int8x8_t i5d = vld1_s8(i5);
      i5 += C8NUM;
      const int8x8_t i6d = vld1_s8(i6);
      i6 += C8NUM;
      const int8x8_t i7d = vld1_s8(i7);
      i7 += C8NUM;

      const int32x2_t s0 = vpaddl_s16(vpaddl_s8(i0d));
      const int32x2_t s1 = vpaddl_s16(vpaddl_s8(i1d));
      const int32x2_t s01 = vpadd_s32(s0, s1);

      const int32x2_t s2 = vpaddl_s16(vpaddl_s8(i2d));
      const int32x2_t s3 = vpaddl_s16(vpaddl_s8(i3d));
      const int32x2_t s23 = vpadd_s32(s2, s3);

      const int32x4_t s0123 = vcombine_s32(s01, s23);

      const int32x2_t s4 = vpaddl_s16(vpaddl_s8(i4d));
      const int32x2_t s5 = vpaddl_s16(vpaddl_s8(i5d));
      const int32x2_t s45 = vpadd_s32(s4, s5);

      const int32x2_t s6 = vpaddl_s16(vpaddl_s8(i6d));
      const int32x2_t s7 = vpaddl_s16(vpaddl_s8(i7d));
      const int32x2_t s67 = vpadd_s32(s6, s7);

      const int32x4_t s4567 = vcombine_s32(s45, s67);

      sum0 = vaddq_s32(sum0, s0123);
      sum1 = vaddq_s32(sum1, s4567);

      vst1_s8(pi + 0, i0d);
      vst1_s8(pi + 8, i1d);
      vst1_s8(pi + 16, i2d);
      vst1_s8(pi + 24, i3d);
      vst1_s8(pi + 32, i4d);
      vst1_s8(pi + 40, i5d);
      vst1_s8(pi + 48, i6d);
      vst1_s8(pi + 56, i7d);
      pi += 64;
    }
  }

  int32x4_t zp = vdupq_n_s32(filter_zp);
  vst1q_s32(&input_sum[0], vmulq_s32(sum0, zp));
  vst1q_s32(&input_sum[4], vmulq_s32(sum1, zp));
}

void Im2ColOneTilePc(const int8_t *input, const int32_t *input_offsets, const int8_t *zero_buffer, int8_t *packed_input,
                     int32_t *input_sum, int kernel_plane, int input_channels, int output_channels,
                     int32_t *filter_zp) {
  int8_t *pi = packed_input;
  const int32_t *ib = input_offsets;

  int32x2_t sum0 = vdup_n_s32(0);
  int32x2_t sum1 = vdup_n_s32(0);
  int32x2_t sum2 = vdup_n_s32(0);
  int32x2_t sum3 = vdup_n_s32(0);

  for (size_t j = 0; j < kernel_plane; j++) {
    const int off0 = *ib++;
    const int off1 = *ib++;
    const int off2 = *ib++;
    const int off3 = *ib++;
    const int off4 = *ib++;
    const int off5 = *ib++;
    const int off6 = *ib++;
    const int off7 = *ib++;

    const int8_t *i0 = off0 == INPUT_ZERO_OFFSET ? zero_buffer : input + off0;
    const int8_t *i1 = off1 == INPUT_ZERO_OFFSET ? zero_buffer : input + off1;
    const int8_t *i2 = off2 == INPUT_ZERO_OFFSET ? zero_buffer : input + off2;
    const int8_t *i3 = off3 == INPUT_ZERO_OFFSET ? zero_buffer : input + off3;
    const int8_t *i4 = off4 == INPUT_ZERO_OFFSET ? zero_buffer : input + off4;
    const int8_t *i5 = off5 == INPUT_ZERO_OFFSET ? zero_buffer : input + off5;
    const int8_t *i6 = off6 == INPUT_ZERO_OFFSET ? zero_buffer : input + off6;
    const int8_t *i7 = off7 == INPUT_ZERO_OFFSET ? zero_buffer : input + off7;

    for (size_t k = 0; k < input_channels / C8NUM; k++) {
      const int8x8_t i0d = vld1_s8(i0);
      i0 += C8NUM;
      const int8x8_t i1d = vld1_s8(i1);
      i1 += C8NUM;
      const int8x8_t i2d = vld1_s8(i2);
      i2 += C8NUM;
      const int8x8_t i3d = vld1_s8(i3);
      i3 += C8NUM;
      const int8x8_t i4d = vld1_s8(i4);
      i4 += C8NUM;
      const int8x8_t i5d = vld1_s8(i5);
      i5 += C8NUM;
      const int8x8_t i6d = vld1_s8(i6);
      i6 += C8NUM;
      const int8x8_t i7d = vld1_s8(i7);
      i7 += C8NUM;

      const int32x2_t s0 = vpaddl_s16(vpaddl_s8(i0d));
      const int32x2_t s1 = vpaddl_s16(vpaddl_s8(i1d));
      const int32x2_t s01 = vpadd_s32(s0, s1);

      const int32x2_t s2 = vpaddl_s16(vpaddl_s8(i2d));
      const int32x2_t s3 = vpaddl_s16(vpaddl_s8(i3d));
      const int32x2_t s23 = vpadd_s32(s2, s3);

      const int32x2_t s4 = vpaddl_s16(vpaddl_s8(i4d));
      const int32x2_t s5 = vpaddl_s16(vpaddl_s8(i5d));
      const int32x2_t s45 = vpadd_s32(s4, s5);

      const int32x2_t s6 = vpaddl_s16(vpaddl_s8(i6d));
      const int32x2_t s7 = vpaddl_s16(vpaddl_s8(i7d));
      const int32x2_t s67 = vpadd_s32(s6, s7);

      sum0 = vadd_s32(sum0, s01);
      sum1 = vadd_s32(sum1, s23);
      sum2 = vadd_s32(sum2, s45);
      sum3 = vadd_s32(sum3, s67);

      vst1_s8(pi + 0, i0d);
      vst1_s8(pi + 8, i1d);
      vst1_s8(pi + 16, i2d);
      vst1_s8(pi + 24, i3d);
      vst1_s8(pi + 32, i4d);
      vst1_s8(pi + 40, i5d);
      vst1_s8(pi + 48, i6d);
      vst1_s8(pi + 56, i7d);
      pi += 64;
    }
  }

  int32_t *input_sum_oc = input_sum;
  int oc8 = UP_ROUND(output_channels, C8NUM);

  for (int oci = 0; oci < oc8; oci += C8NUM) {
    int32x4_t zp0 = vld1q_s32(&filter_zp[oci + 0]);
    int32x4_t zp1 = vld1q_s32(&filter_zp[oci + 4]);

    vst1q_s32(&input_sum_oc[0 * C8NUM + 0], vmulq_lane_s32(zp0, sum0, 0));
    vst1q_s32(&input_sum_oc[0 * C8NUM + 4], vmulq_lane_s32(zp1, sum0, 0));

    vst1q_s32(&input_sum_oc[1 * C8NUM + 0], vmulq_lane_s32(zp0, sum0, 1));
    vst1q_s32(&input_sum_oc[1 * C8NUM + 4], vmulq_lane_s32(zp1, sum0, 1));

    vst1q_s32(&input_sum_oc[2 * C8NUM + 0], vmulq_lane_s32(zp0, sum1, 0));
    vst1q_s32(&input_sum_oc[2 * C8NUM + 4], vmulq_lane_s32(zp1, sum1, 0));

    vst1q_s32(&input_sum_oc[3 * C8NUM + 0], vmulq_lane_s32(zp0, sum1, 1));
    vst1q_s32(&input_sum_oc[3 * C8NUM + 4], vmulq_lane_s32(zp1, sum1, 1));

    vst1q_s32(&input_sum_oc[4 * C8NUM + 0], vmulq_lane_s32(zp0, sum2, 0));
    vst1q_s32(&input_sum_oc[4 * C8NUM + 4], vmulq_lane_s32(zp1, sum2, 0));

    vst1q_s32(&input_sum_oc[5 * C8NUM + 0], vmulq_lane_s32(zp0, sum2, 1));
    vst1q_s32(&input_sum_oc[5 * C8NUM + 4], vmulq_lane_s32(zp1, sum2, 1));

    vst1q_s32(&input_sum_oc[6 * C8NUM + 0], vmulq_lane_s32(zp0, sum3, 0));
    vst1q_s32(&input_sum_oc[6 * C8NUM + 4], vmulq_lane_s32(zp1, sum3, 0));

    vst1q_s32(&input_sum_oc[7 * C8NUM + 0], vmulq_lane_s32(zp0, sum3, 1));
    vst1q_s32(&input_sum_oc[7 * C8NUM + 4], vmulq_lane_s32(zp1, sum3, 1));

    input_sum_oc += C8NUM * C8NUM;
  }
}

void ConvInt8Bolt(int8_t *input_data, int8_t *packed_input, int32_t *input_offsets, int8_t *zero_buffer,
                  int8_t *packed_weight, const int32_t *bias_data, int8_t *output_data, int32_t *filter_zp,
                  int32_t *input_sum, int task_id, ConvParameter *conv_param) {
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int tile_n = conv_param->tile_num_;
  int output_count = conv_param->output_h_ * conv_param->output_w_;
  int output_count_tiled = UP_ROUND(output_count, C8NUM);

  NNACL_CHECK_ZERO_RETURN(tile_n);

  int output_tile_count = UP_DIV(output_count, tile_n);
  int kernel_plane = conv_param->kernel_h_ * conv_param->kernel_w_;
  int input_sum_offset;

  int up_round_oc = UP_ROUND(out_channel, C8NUM);
  int unit_size = UP_ROUND(kernel_plane * in_channel, C8NUM);

  bool per_channel = false;
  if (conv_param->conv_quant_arg_.per_channel_ & FILTER_PER_CHANNEL) {
    input_sum_offset = tile_n * up_round_oc;
    per_channel = true;
  } else {
    input_sum_offset = tile_n;
    per_channel = false;
  }

  for (int b = 0; b < conv_param->input_batch_; b++) {
    int out_batch_offset = b * out_channel * conv_param->output_h_ * conv_param->output_w_;
    for (int thread_id = task_id; thread_id < output_tile_count; thread_id += conv_param->thread_num_) {
      int start_index = thread_id * tile_n;
      int real_cal_num = (output_count - start_index) < tile_n ? (output_count - start_index) : tile_n;
      int32_t *tmp_input_sum = input_sum + task_id * input_sum_offset;
      int8_t *gemm_input = packed_input + task_id * unit_size * tile_n;
      int input_offsets_start = b * output_count_tiled * kernel_plane + start_index * kernel_plane;

      if (!per_channel) {
        Im2ColOneTilePt(input_data, input_offsets + input_offsets_start, zero_buffer, gemm_input, tmp_input_sum,
                        kernel_plane, in_channel, conv_param->conv_quant_arg_.filter_quant_args_[0].zp_);
      } else {
        Im2ColOneTilePc(input_data, input_offsets + input_offsets_start, zero_buffer, gemm_input, tmp_input_sum,
                        kernel_plane, in_channel, out_channel, filter_zp);
      }

      int out_offset = thread_id * tile_n * out_channel + out_batch_offset;
      int8_t *gemm_output = output_data + out_offset;

      MatmulDpInt8Bolt(gemm_input, packed_weight, gemm_output, UP_ROUND(real_cal_num, C8NUM),
                       UP_ROUND(out_channel, C8NUM), unit_size, tmp_input_sum, bias_data,
                       conv_param->conv_quant_arg_.out_act_min_[0], conv_param->conv_quant_arg_.out_act_max_[0],
                       conv_param->conv_quant_arg_.output_quant_args_[0].zp_,
                       conv_param->conv_quant_arg_.quant_multiplier_, conv_param->conv_quant_arg_.left_shift_,
                       conv_param->conv_quant_arg_.right_shift_, real_cal_num, out_channel, out_channel, per_channel);
    }
  }
}

#endif
