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

#include <string.h>
#include "src/backend/arm/opclib/winograd_transform.h"

extern "C" {
#ifdef ENABLE_ARM64
#ifdef ENABLE_FP16
void IndirectGemmFp16_16x8(float16_t *output, float16_t *input, float16_t *weight, float16_t *bias, size_t step,
                           size_t ic4, size_t oc8, size_t offset, size_t mode, size_t writeC4, size_t relu,
                           size_t relu6);
#endif
void IndirectGemmInt16to32_8x4(int32_t *dst, const int16_t *src, const int16_t *weight, size_t ic8, size_t oc4,
                               size_t offset);
#endif
}

#ifdef ENABLE_FP16
#ifndef __aarch64__
void IndirectGemmFp16_16x8(float16_t *output, float16_t *input, float16_t *weight, float16_t *bias, size_t step,
                           size_t ic4, size_t out_channel, size_t offset, size_t mode, size_t writeC4, size_t relu,
                           size_t relu6) {
  int tile_n = 16;
  int out_channel_block = 8;
  int oc8 = UP_DIV(out_channel, out_channel_block);
  for (int i = 0; i < out_channel; i++) {
    int oc8_block = i / 8;
    int oc8_res = i % 8;
    int weight_oc_offset = oc8_block * step * ic4 * C4NUM * C8NUM + oc8_res;
    for (int k = 0; k < tile_n; k++) {
      int input_tile_offset = k * C4NUM;
      int out_tile_offset = i + k * out_channel;

      float16_t tmp_out = 0;
      for (int n = 0; n < step; n++) {
        int input_kw_offset = input_tile_offset + n * tile_n * ic4 * C4NUM;
        int weight_kw_offset = weight_oc_offset + n * ic4 * C4NUM * C8NUM;
        for (int j = 0; j < ic4; j++) {
          int input_ic4_offset = input_kw_offset + j * tile_n * C4NUM;
          int weight_ic4_offset = weight_kw_offset + j * C4NUM * C8NUM;
          for (int m = 0; m < C4NUM; m++) {
            int input_c4_offset = input_ic4_offset + m;
            int weight_c4_offset = weight_ic4_offset + m * C8NUM;
            tmp_out += (input + input_c4_offset)[0] * (weight + weight_c4_offset)[0];
          }
        }
      }

      (output + out_tile_offset)[0] = tmp_out;
    }
  }
}

void IndirectGemmFp16_16x8_tmp(float16_t *output, float16_t *input, float16_t *weight, const float16_t *bias,
                               size_t step, size_t ic4, size_t output_channel, size_t offset, size_t mode,
                               size_t writeC4, size_t relu, size_t relu6) {
  int tile_num = 16;
  if (mode) {
    for (int i = 0; i < tile_num; i++) {
      int input_tile_offset = i * C4NUM;
      int output_tile_offset = i * output_channel * 36;
      for (int j = 0; j < output_channel; j++) {
        int oc8_block = j / 8;
        int oc8_res = j % 8;
        int weight_oc_offset = oc8_block * 36 * ic4 * C4NUM * 8 + oc8_res;
        // todo nc4hw4 -> nhwc
        int out_oc_offset = output_tile_offset + oc8_block * 36 * C8NUM + oc8_res;

        for (int n = 0; n < step; n++) {
          int input_kw_offset = input_tile_offset + n * ic4 * C4NUM * tile_num;
          int weight_kw_offset = weight_oc_offset + n * ic4 * C4NUM * 8;
          int output_kw_offset = out_oc_offset + n * C8NUM;
          float16_t acc = 0;

          for (int k = 0; k < ic4; k++) {
            int input_ic4_offset = input_kw_offset + k * tile_num * C4NUM;
            int weight_ic4_offset = weight_kw_offset + k * C4NUM * 8;
            for (int m = 0; m < 4; m++) {
              int input_ic_offset = input_ic4_offset + m;
              int weight_ic_offset = weight_ic4_offset + m * 8;
              acc += (weight + weight_ic_offset)[0] * (input + input_ic_offset)[0];
            }
          }

          (output + output_kw_offset)[0] = acc;
        }
      }
    }
  } else {
  }
}
#endif
#endif

void IndirectGemmInt8To32_8x4(uint8_t *dst, int32_t *tmp_dst, const int8_t *src, const int8_t *weight,
                              const int32_t *bias, int ic4, size_t kernel_plane, size_t output_channel,
                              const int32_t *input_sum, ConvParameter *conv_param) {
  int tile_num = 24;
  int32_t shift_before = conv_param->quant_arg_.left_shift_;
  int32_t shift_after = conv_param->quant_arg_.right_shift_;
  int32_t out_multiplier = conv_param->quant_arg_.quant_multiplier_;
  int32_t out_zp = conv_param->quant_arg_.output_zero_point_;
  int32_t act_min = conv_param->quant_arg_.out_act_min_;
  int32_t act_max = conv_param->quant_arg_.out_act_max_;

  for (int oc = 0; oc < output_channel; oc++) {
    int oc4_block = oc / C4NUM;
    int oc4_res = oc % C4NUM;
    int weight_oc4_offset = oc4_block * C4NUM * kernel_plane * ic4 * C4NUM + oc4_res * C4NUM;
    int dst_oc_offset = oc;
    for (int n = 0; n < tile_num; n++) {
      int src_tile_offset = n * C4NUM;
      int dst_tile_offset = dst_oc_offset + n * output_channel;

      for (int b = 0; b < kernel_plane; b++) {
        int src_plane_offset = src_tile_offset + b * tile_num * ic4 * C4NUM;
        int weight_plane_offset = weight_oc4_offset + b * C4NUM * ic4 * C4NUM;
        for (int i = 0; i < ic4; i++) {
          int src_ic4_offset = src_plane_offset + i * tile_num * C4NUM;
          int weight_ic4_offset = weight_plane_offset + i * C4NUM * C4NUM;
          for (int j = 0; j < C4NUM; j++) {
            int weight_ic_offset = weight_ic4_offset + j;
            tmp_dst[dst_tile_offset] += weight[weight_ic_offset] * src[src_ic4_offset + j];
          }  // in c4num loop
        }    // ic4 loop
      }      // kernel_plane loop
      tmp_dst[dst_tile_offset] -= input_sum[n];
      int result = tmp_dst[dst_tile_offset] + bias[oc];
      result = RoundingDivideByPOT(
        SaturatingRoundingDoublingHighMul(result * (1 << (unsigned int)shift_before), out_multiplier), -shift_after);
      result += out_zp;
      result = result > act_min ? result : act_min;
      result = result < act_max ? result : act_max;
      dst[dst_tile_offset] = (uint8_t)result;
    }  // tile_num loop
  }    // output_channel loop
}

void Conv3x3Uint8Gemm(int32_t *dst, const int16_t *src, const int16_t *weight, int oc, int ic8, size_t real_cal_num) {
  int oc4 = UP_DIV(oc, 4);
#ifdef MS_USE_NEON
  IndirectGemmInt16to32_8x4(dst, src, weight, ic8, oc4, oc4 * 4 * 16 * sizeof(int32_t));
#else
  for (int c = 0; c < oc4; c++) {
    int filter_oc_offset = c * 16 * ic8 * C8NUM * C4NUM;
    int dst_oc_offset = c * 16 * C4NUM;
    for (int n = 0; n < real_cal_num; n++) {
      int src_tile_offset = n * C8NUM;
      int dst_tile_offset = dst_oc_offset + n * oc4 * C4NUM * 16;
      for (int i = 0; i < 4; i++) {
        int filter_h_offset = filter_oc_offset + i * 4 * ic8 * C8NUM * C4NUM;
        int src_h_offset = src_tile_offset + i * C8NUM * ic8 * C8NUM * C4NUM;
        int dst_h_offset = dst_tile_offset + i * 4 * 4;
        for (int m = 0; m < 4; m++) {
          int filter_w_offset = filter_h_offset + m * 4 * C8NUM * ic8;
          int src_w_offset = src_h_offset + m * 8 * ic8 * C8NUM;
          int dst_w_offset = dst_h_offset + m * C4NUM;

          int32_t acc[4] = {0};
          for (int z = 0; z < 4; z++) {
            int filter_offset = filter_w_offset + z;
            for (int j = 0; j < ic8; j++) {
              int filter_c8_offset = filter_offset + j * 4 * 8;
              int src_c8_offset = src_w_offset + j * 8 * 8;

              for (int k = 0; k < 8; k++) {
                const int16_t *w_ptr = weight + filter_c8_offset + k * 4;
                const int16_t *input_ptr = src + src_c8_offset + k;
                acc[z] += w_ptr[0] * input_ptr[0];
              }
            }
            (dst + dst_w_offset + z)[0] = acc[z];
          }
        }
      }
    }
  }
#endif
}

// fp32 conv common
void ConvFp32(float *input_data, float *packed_weight, const float *bias_data, float *output_data,
              ConvParameter *conv_param) {
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int in_batch = conv_param->input_batch_;
  int in_channel = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;
  int out_channel = conv_param->output_channel_;

  int is_relu = 0, is_relu6 = 0;
  if (conv_param->act_type_ == ACTIVATION_RELU) {
    is_relu = 1;
  } else if (conv_param->act_type_ == ACTIVATION_RELU6) {
    is_relu6 = 1;
  } else {
  }

  // todo
  int thread_count = 1;
  int tile_n = 8;
  int output_count = out_h * out_w;
  int output_tile_count = UP_DIV(output_count, tile_n);

  int inchannel_block = 4;
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int unit_size = kernel_plane * channel_block * inchannel_block;
  int packed_input_size = output_tile_count * tile_n * unit_size;

  float *packed_input = (float *)malloc(in_batch * packed_input_size * sizeof(float));
  memset(packed_input, 0, in_batch * packed_input_size * sizeof(float));

  float *gemm_weight = (float *)packed_weight;
  // we accumulate 4 channels per time for input blocks
  int ic4 = UP_DIV(in_channel, 4);
  int conv_depth = kernel_h * kernel_w;
  // bytes from one output's i-th channel to the next output's i-th channel
  // we write 32 bytes per st1 instruction, after which the pointer in register will step 32B forward
  size_t output_offset = out_channel * sizeof(float);

  for (int b = 0; b < in_batch; b++) {
    int in_batch_offset = b * in_channel * in_h * in_w;
    int out_batch_offset = b * out_channel * out_h * out_w;
    int gemm_in_batch_offset = b * packed_input_size;
    for (int thread_id = 0; thread_id < output_tile_count; thread_id += thread_count) {
      int start_index = thread_id * tile_n;
      int real_cal_num = (output_count - start_index) < tile_n ? (output_count - start_index) : tile_n;
      float *gemm_input = packed_input + thread_id * unit_size * tile_n + gemm_in_batch_offset;
      Im2ColPackUnitFp32(input_data + in_batch_offset, conv_param, gemm_input, real_cal_num, start_index);

      int out_offset = thread_id * tile_n * out_channel + out_batch_offset;
      if (real_cal_num == tile_n) {
        float *gemm_output = output_data + out_offset;
        IndirectGemmFp32_8x8(gemm_output, gemm_input, gemm_weight, bias_data, conv_depth, ic4, out_channel,
                             output_offset, 0, 0, is_relu, is_relu6);
      } else {
        // res part
        float *tmp_output = (float *)malloc(tile_n * out_channel * sizeof(float));
        IndirectGemmFp32_8x8(tmp_output, gemm_input, gemm_weight, bias_data, conv_depth, ic4, out_channel,
                             output_offset, 0, 0, is_relu, is_relu6);
        memcpy(output_data + out_offset, tmp_output, real_cal_num * out_channel * sizeof(float));
        free(tmp_output);
      }
    }
  }
  free(packed_input);
}

// fp32 conv1x1 strassen matmul
void Conv1x1Fp32(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
                 ConvParameter *conv_param, StrassenMatMulParameter *matmul_param, float *a_host, float *b_host) {
  StrassenMatmul(input_data, weight_data, output_data, matmul_param, FP32_STRASSEN_MAX_RECURSION, 0, a_host, b_host);
  PostConvFunc(output_data, bias_data, conv_param);
}

// fp32 conv winograd
void ConvWinogardFp32(float *input_data, float *weight_data, const float *bias_data, float *output_data,
                      ConvParameter *conv_param, int output_unit) {
  //  int channel_in = conv_param->input_channel_;
  //  int channel_out = conv_param->output_channel_;
  //  int input_h = conv_param->input_h_;
  //  int input_w = conv_param->input_w_;
  //  int kernel_unit = conv_param->kernel_h_;
  //  int output_h = conv_param->output_h_;
  //  int output_w = conv_param->output_w_;
  //  int input_unit = output_unit + kernel_unit - 1;
  //  int in_channel_block_num = UP_DIV(channel_in, BLOCK);
  //  int out_channel_block_num = UP_DIV(channel_out, BLOCK);
  //
  //  // to store tmp data
  //  float *tmp_data = (float *)(malloc(BLOCK * input_unit * input_unit * sizeof(float)));
  //  memset(tmp_data, 0, BLOCK * input_unit * input_unit * sizeof(float));
  //  // for input is not enough situation
  //  float *insufficient_tmp_data = (float *)(malloc(BLOCK * input_unit * input_unit * sizeof(float)));
  //  memset(insufficient_tmp_data, 0, BLOCK * input_unit * input_unit * sizeof(float));
  //
  //  // step 1 : filter transform (can pre-process)
  //  // todo
  //  float *trans_weight;
  //  WinogradFilterTransPrepare(trans_weight, input_unit, in_channel_block_num, out_channel_block_num);
  //  WinogradFilterTransform(weight_data, trans_weight, kernel_unit, input_unit, conv_param);
  //
  //  // step 2 : input transform (online)
  //  InputTransFucParam *input_trans_func_param = new InputTransFucParam;
  //  // todo
  //  float *trans_input;
  //  WinogradInputTransPrepare(trans_input, input_trans_func_param, conv_param, output_unit);
  //  float *tmp_input_data = (float *)(malloc(input_h * input_w * in_channel_block_num * BLOCK * sizeof(float)));
  //  memset(tmp_input_data, 0, input_h * input_w * in_channel_block_num * BLOCK * sizeof(float));
  //  int plane_stride = in_channel_block_num * BLOCK;
  //  for (int i = 0; i < input_w * input_h; i++) {
  //    memcpy(tmp_input_data + i * plane_stride, input_data + i * channel_in, channel_in * sizeof(float));
  //  }
  //  WinogradInputTransform(tmp_input_data, trans_input, tmp_data, insufficient_tmp_data, input_trans_func_param);
  //
  //  // step 3 : gemm
  //  // todo
  //  //  auto trans_weight_data = reinterpret_cast<float *>(trans_weight->data_);
  //  //  auto trans_input_data = reinterpret_cast<float *>(trans_input->data_);
  //  float *gemm_out = (float *)(malloc(output_h * output_w * out_channel_block_num * BLOCK * sizeof(float)));
  //  //  Gemm(trans_input_data, trans_weight_data, gemm_out, conv_param, bias_data);
  //
  //  // step 4 : output transform
  //  float *tmp_out_data = (float *)(malloc(output_h * output_w * out_channel_block_num * BLOCK * sizeof(float)));
  //  auto out_trans_func_param = new OutputTransFucParam;
  //  WinogradOutputTransPrepare(out_trans_func_param, conv_param, output_unit);
  //  WinogradOutputTransform(gemm_out, tmp_out_data, tmp_data, insufficient_tmp_data, out_trans_func_param);
  //
  //  //  // unpack output data
  //  //  Unpack(tmp_out_data, output_data, channel_out, output_h, output_w);
  //
  //  // todo
  //  //  // post processing (bias add, relu, relu6)
  //  //  ConvPostFunc(output_data, bias_data, channel_out, conv_param->fp_out_act_min_, conv_param->fp_out_act_max_);
  //
  //  // finally, free tmp buffer
  //  delete input_trans_func_param;
  //  delete trans_weight;
  //  delete trans_input;
  //  delete out_trans_func_param;
  //  free(tmp_data);
  //  free(insufficient_tmp_data);
  //  free(tmp_input_data);
  //  free(gemm_out);
  //  free(tmp_out_data);
}

// fp32 conv3x3
void Conv3x3Fp32(float *input_data, float *transed_weight, const float *bias_data, float *output_data,
                 ConvParameter *conv_param) {
  // todo
  int thread_count = 1;
  int ic4 = UP_DIV(conv_param->input_channel_, C4NUM);
  int oc4 = UP_DIV(conv_param->output_channel_, C4NUM);

  size_t tile_buffer_size = thread_count * TILE_NUM * 16 * ic4 * C4NUM * sizeof(float);
  float *tile_buffer = (float *)malloc(tile_buffer_size);
  memset(tile_buffer, 0, tile_buffer_size);

  size_t block_unit_buffer_size = thread_count * 4 * 4 * C4NUM * sizeof(float);
  float *block_unit_buffer = (float *)malloc(block_unit_buffer_size);
  memset(block_unit_buffer, 0, block_unit_buffer_size);

  size_t tmp_dst_buffer_size = thread_count * TILE_NUM * 16 * oc4 * C4NUM * sizeof(float);
  float *tmp_dst_buffer = (float *)malloc(tmp_dst_buffer_size);
  memset(tmp_dst_buffer, 0, tmp_dst_buffer_size);

  int output_batch = conv_param->output_batch_;
  int output_channel = conv_param->output_channel_;
  int output_w = conv_param->output_w_;
  int output_h = conv_param->output_h_;
  size_t tmp_out_size = oc4 * C4NUM * output_batch * output_w * output_h * sizeof(float);
  float *tmp_out = (float *)malloc(tmp_out_size);
  memset(tmp_out, 0, tmp_out_size);

  int out_w_block = UP_DIV(conv_param->output_w_, OUPUT_UNIT);
  int out_h_block = UP_DIV(conv_param->output_h_, OUPUT_UNIT);
  int output_count = out_w_block * out_h_block;
  int output_tile_count = UP_DIV(output_count, TILE_NUM);

  int input_batch = conv_param->input_batch_;
  for (int batch = 0; batch < input_batch; batch++) {
    // todo multi thread
    for (int thread_id = 0; thread_id < output_tile_count; thread_id += thread_count) {
      int start_index = thread_id * TILE_NUM;
      int real_cal_num = (output_count - start_index) < TILE_NUM ? (output_count - start_index) : TILE_NUM;

      // todo multi thread
      /*      auto tmp_tile_buffer = tile_buffer + xxx;*/
      Conv3x3Fp32InputTransform(input_data, tile_buffer, block_unit_buffer, start_index, real_cal_num, out_w_block,
                                conv_param);

      // todo GEMM
      IndirectGemmFp32_8x8(tmp_dst_buffer, tile_buffer, transed_weight, NULL, 16, ic4, UP_DIV(output_channel, 4) * 4,
                           UP_DIV(output_channel, 4) * 64 * sizeof(float), 1, 1, 0, 0);

      Conv3x3Fp32OutputTransform(tmp_dst_buffer, tmp_out, bias_data, start_index, real_cal_num, out_w_block,
                                 conv_param);
      //      Conv3x3Fp32OutputTransform(tmp_dst_buffer, output_data, bias_data, start_index, real_cal_num, out_w_block,
      //                                 conv_param);
    }
  }

  // get real output
  for (int batch = 0; batch < output_batch; batch++) {
    // todo
    // int batch_size = batch * output_channel * output_h * output_w;
    C4UnpackToHwcFp32(tmp_out, output_data, output_channel, output_h, output_w);
  }

  free(tile_buffer);
  free(block_unit_buffer);
  free(tmp_dst_buffer);
  free(tmp_out);
}

#ifdef ENABLE_FP16
// fp16 convolution common (im2col+gemm)
void ConvFp16(float16_t *input_data, float16_t *packed_weight, float16_t *bias_data, float16_t *output_data,
              ConvParameter *conv_param) {
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int in_batch = conv_param->input_batch_;
  int in_channel = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;
  int out_channel = conv_param->output_channel_;

  // todo
  int thread_count = 1;
  int tile_n = 16;
  int output_count = out_h * out_w;
  int output_tile_count = UP_DIV(output_count, tile_n);

  int inchannel_block = 4;
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int unit_size = kernel_plane * channel_block * inchannel_block;
  int packed_input_size = output_tile_count * tile_n * unit_size;

  float16_t *packed_input = (float16_t *)malloc(in_batch * packed_input_size * sizeof(float16_t));
  memset(packed_input, 0, in_batch * packed_input_size * sizeof(float16_t));

  float16_t *gemm_weight = (float16_t *)packed_weight;
  // we accumulate 4 channels per time for input blocks
  int ic4 = UP_DIV(in_channel, 4);
  int oc8 = UP_DIV(in_channel, 8);
  int conv_depth = kernel_h * kernel_w;
  // bytes from one output's i-th channel to the next output's i-th channel
  // we write 32 bytes per st1 instruction, after which the pointer in register will step 32B forward
  int output_offset = out_channel * sizeof(float16_t);

  for (int b = 0; b < in_batch; b++) {
    int in_batch_offset = b * in_channel * in_h * in_w;
    int out_batch_offset = b * out_channel * out_h * out_w;
    int gemm_in_batch_offset = b * packed_input_size;
    for (int thread_id = 0; thread_id < output_tile_count; thread_id += thread_count) {
      int start_index = thread_id * tile_n;
      int real_cal_num = (output_count - start_index) < tile_n ? (output_count - start_index) : tile_n;
      float16_t *gemm_input = (float16_t *)packed_input + thread_id * unit_size * tile_n + gemm_in_batch_offset;
      Im2ColPackUnitFp16(input_data + in_batch_offset, conv_param, gemm_input, real_cal_num, start_index);

      int out_offset = thread_id * tile_n * out_channel + out_batch_offset;
      if (real_cal_num == tile_n) {
        float16_t *gemm_output = output_data + out_offset;
        IndirectGemmFp16_16x8(gemm_output, gemm_input, gemm_weight, bias_data, conv_depth, ic4, out_channel,
                              UP_DIV(out_channel, 8) * 8 * sizeof(float16_t), 0, 0, 0, 0);
      } else {
        // res part
        float16_t *tmp_output = (float16_t *)malloc(tile_n * out_channel * sizeof(float16_t));
        IndirectGemmFp16_16x8(tmp_output, gemm_input, gemm_weight, bias_data, conv_depth, ic4, out_channel,
                              UP_DIV(out_channel, 8) * 8 * sizeof(float16_t), 0, 0, 0, 0);
        memcpy(output_data + out_offset, tmp_output, real_cal_num * out_channel * sizeof(float16_t));
        free(tmp_output);
      }
    }
  }

  free(packed_input);
}

// fp16 conv3x3
void Conv3x3Fp16(float16_t *input_data, float16_t *transed_weight, const float16_t *bias_data, float16_t *output_data,
                 ConvParameter *conv_param) {
  // todo
  int thread_count = 1;
  int tile_num = 16;
  int ic4 = UP_DIV(conv_param->input_channel_, C4NUM);
  int oc8 = UP_DIV(conv_param->output_channel_, C8NUM);

  size_t tile_buffer_size = thread_count * tile_num * 36 * ic4 * C4NUM * sizeof(float16_t);
  float16_t *tile_buffer = (float16_t *)malloc(tile_buffer_size);
  memset(tile_buffer, 0, tile_buffer_size);

  size_t block_unit_buffer_size = thread_count * 6 * 6 * C4NUM * sizeof(float16_t);
  float16_t *block_unit_buffer = (float16_t *)malloc(block_unit_buffer_size);
  memset(block_unit_buffer, 0, block_unit_buffer_size);

  size_t tmp_dst_buffer_size = thread_count * tile_num * 36 * oc8 * C8NUM * sizeof(float16_t);
  float16_t *tmp_dst_buffer = (float16_t *)malloc(tmp_dst_buffer_size);
  memset(tmp_dst_buffer, 0, tmp_dst_buffer_size);

  int output_batch = conv_param->output_batch_;
  int output_channel = conv_param->output_channel_;
  int output_w = conv_param->output_w_;
  int output_h = conv_param->output_h_;

  int out_w_block = UP_DIV(conv_param->output_w_, 4);
  int out_h_block = UP_DIV(conv_param->output_h_, 4);
  int output_count = out_w_block * out_h_block;
  int output_tile_count = UP_DIV(output_count, tile_num);

  size_t tmp_out_size = oc8 * C8NUM * output_batch * out_w_block * out_h_block * 16 * sizeof(float16_t);
  float16_t *tmp_out = (float16_t *)malloc(tmp_out_size);
  memset(tmp_out, 0, tmp_out_size);

  int input_batch = conv_param->input_batch_;
  for (int batch = 0; batch < input_batch; batch++) {
    // todo multi thread
    for (int thread_id = 0; thread_id < output_tile_count; thread_id += thread_count) {
      int start_index = thread_id * tile_num;
      int real_cal_num = (output_count - start_index) < tile_num ? (output_count - start_index) : tile_num;

      // todo multi thread
      /*      auto tmp_tile_buffer = tile_buffer + xxx;*/
      Conv3x3Fp16InputTransform(input_data, tile_buffer, block_unit_buffer, start_index, real_cal_num, out_w_block,
                                conv_param);

      // todo GEMM
      IndirectGemmFp16_16x8(tmp_dst_buffer, tile_buffer, transed_weight, NULL, 36, ic4, oc8 * C8NUM,
                            oc8 * C8NUM * 36 * sizeof(float16_t), 1, 1, 0, 0);

      Conv3x3Fp16OutputTransform(tmp_dst_buffer, tmp_out, bias_data, start_index, real_cal_num, out_w_block,
                                 conv_param);
    }
  }

  // get real output
  // todo
  for (int batch = 0; batch < output_batch; batch++) {
    int batch_size = batch * output_channel * output_h * output_w;
    for (int h = 0; h < output_h; h++) {
      for (int w = 0; w < output_w; w++) {
        for (int c = 0; c < output_channel; c++) {
          int oc8_block = c / 8;
          int oc8_res = c % 8;
          int src_offset = oc8_block * 8 * out_w_block * out_h_block * 16 + 8 * (h * out_w_block * 4 + w) + oc8_res;
          int dst_offset = (h * output_w + w) * output_channel + c;
          (output_data + dst_offset)[0] = (tmp_out + src_offset)[0];
        }
      }
    }
  }

  free(tile_buffer);
  free(block_unit_buffer);
  free(tmp_dst_buffer);
  free(tmp_out);
}
#endif

// int8 conv common
void ConvInt8(uint8_t *input_data, int8_t *packed_weight, const int32_t *bias_data, uint8_t *output_data,
              ConvParameter *conv_param) {
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int in_batch = conv_param->input_batch_;
  int in_channel = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;
  int out_channel = conv_param->output_channel_;
  int32_t input_zp = conv_param->quant_arg_.input_zero_point_;

  // todo
  int thread_count = 1;
  int tile_n = 24;
  int output_count = out_h * out_w;
  int output_tile_count = UP_DIV(output_count, tile_n);

  int inchannel_block = C4NUM;
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int unit_size = kernel_plane * channel_block * inchannel_block;
  int packed_input_size = output_tile_count * tile_n * unit_size;

  int8_t *packed_input = (int8_t *)malloc(in_batch * packed_input_size);
  memset(packed_input, 0, in_batch * packed_input_size);
  int32_t *input_sum = (int32_t *)malloc(tile_n * thread_count * sizeof(int32_t));
  memset(input_sum, 0, tile_n * thread_count * sizeof(int32_t));

  int8_t *gemm_weight = (int8_t *)packed_weight;
  // we accumulate 4 channels per time for input blocks
  int ic4 = UP_DIV(in_channel, C4NUM);
//  int conv_depth = kernel_h * kernel_w;
  // bytes from one output's i-th channel to the next output's i-th channel
  // we write 32 bytes per st1 instruction, after which the pointer in register will step 32B forward
//  int output_offset = out_channel * sizeof(uint8_t);

  size_t tmp_dst_size = thread_count * tile_n * out_channel * sizeof(int32_t);
  int32_t *tmp_dst = (int32_t *)malloc(tmp_dst_size);
  memset(tmp_dst, 0, tmp_dst_size);

  for (int b = 0; b < in_batch; b++) {
    int in_batch_offset = b * in_channel * in_h * in_w;
    int out_batch_offset = b * out_channel * out_h * out_w;
    int gemm_in_batch_offset = b * packed_input_size;
    for (int thread_id = 0; thread_id < output_tile_count; thread_id += thread_count) {
      int start_index = thread_id * tile_n;
      int real_cal_num = (output_count - start_index) < tile_n ? (output_count - start_index) : tile_n;
      int32_t *tmp_input_sum = input_sum + thread_id * tile_n;
      int8_t *gemm_input = packed_input + thread_id * unit_size * tile_n + gemm_in_batch_offset;
      // clear tmp buffer before compute
      memset(gemm_input, (int8_t)input_zp, unit_size * tile_n);
      Im2ColPackUnitInt8(input_data + in_batch_offset, gemm_input, real_cal_num, start_index, tmp_input_sum,
                         conv_param);

      int out_offset = thread_id * tile_n * out_channel + out_batch_offset;
      if (real_cal_num == tile_n) {
        uint8_t *gemm_output = output_data + out_offset;
        IndirectGemmInt8To32_8x4(gemm_output, tmp_dst, gemm_input, gemm_weight, bias_data, ic4, kernel_plane,
                                 out_channel, input_sum, conv_param);
      } else {
        // res part
        uint8_t *tmp_out = (uint8_t *)malloc(tile_n * out_channel);
        IndirectGemmInt8To32_8x4(tmp_out, tmp_dst, gemm_input, gemm_weight, bias_data, ic4, kernel_plane, out_channel,
                                 input_sum, conv_param);
        memcpy(output_data + out_offset, tmp_out, real_cal_num * out_channel);
        free(tmp_out);
      }
    }
  }

  free(packed_input);
  free(input_sum);
  free(tmp_dst);
}

// int8 convolution 3x3
void Conv3x3Int8(int16_t *input_data, int16_t *transed_weight, const int32_t *bias_data, uint8_t *output_data,
                 ConvParameter *conv_param) {
  // todo
  int thread_count = 1;
  int ic8 = UP_DIV(conv_param->input_channel_, C8NUM);
  int oc4 = UP_DIV(conv_param->output_channel_, C4NUM);

  size_t tile_buffer_size = thread_count * TILE_NUM * 16 * ic8 * C8NUM * sizeof(int16_t);
  int16_t *tile_buffer = (int16_t *)malloc(tile_buffer_size);
  memset(tile_buffer, 0, tile_buffer_size);

  size_t block_unit_buffer_size = thread_count * 4 * 4 * C8NUM * sizeof(int16_t);
  int16_t *block_unit_buffer = (int16_t *)malloc(block_unit_buffer_size);
  memset(block_unit_buffer, 0, block_unit_buffer_size);

  size_t tmp_dst_buffer_size = thread_count * TILE_NUM * 16 * oc4 * C4NUM * sizeof(int32_t);
  int32_t *tmp_dst_buffer = (int32_t *)malloc(tmp_dst_buffer_size);
  memset(tmp_dst_buffer, 0, tmp_dst_buffer_size);

  int output_batch = conv_param->output_batch_;
  int output_channel = conv_param->output_channel_;
  int output_w = conv_param->output_w_;
  int output_h = conv_param->output_h_;
  size_t tmp_out_size = oc4 * C4NUM * output_batch * output_w * output_h * sizeof(uint8_t);
  uint8_t *tmp_out = (uint8_t *)malloc(tmp_out_size);
  memset(tmp_out, 0, tmp_out_size);

  int out_w_block = UP_DIV(conv_param->output_w_, OUPUT_UNIT);
  int out_h_block = UP_DIV(conv_param->output_h_, OUPUT_UNIT);
  int output_count = out_w_block * out_h_block;
  int output_tile_count = UP_DIV(output_count, TILE_NUM);

  int input_batch = conv_param->input_batch_;
  for (int batch = 0; batch < input_batch; batch++) {
    // todo multi thread
    for (int thread_id = 0; thread_id < output_tile_count; thread_id += thread_count) {
      int start_index = thread_id * TILE_NUM;
      int real_cal_num = (output_count - start_index) < TILE_NUM ? (output_count - start_index) : TILE_NUM;

      // todo multi thread
      /*      auto tmp_tile_buffer = tile_buffer + xxx;*/
      Conv3x3Uint8InputTransform(input_data, tile_buffer, block_unit_buffer, start_index, real_cal_num, out_w_block,
                                 conv_param);
      // todo GEMM
      Conv3x3Uint8Gemm(tmp_dst_buffer, tile_buffer, transed_weight, output_channel, ic8, real_cal_num);

      Conv3x3Uint8OutputTransform(tmp_dst_buffer, tmp_out, bias_data, start_index, real_cal_num, out_w_block,
                                  conv_param);
    }
  }

  // get real output
  for (int batch = 0; batch < output_batch; batch++) {
    // todo
    // int batch_size = batch * output_channel * output_h * output_w;
    C4UnpackToHwcInt8(tmp_out, output_data, output_channel, output_h, output_w);
  }

  free(tile_buffer);
  free(block_unit_buffer);
  free(tmp_dst_buffer);
  free(tmp_out);
}

void DwConv(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
            ConvParameter *conv_param) {
  // only implement by c
  for (int b = 0; b < conv_param->output_batch_; b++) {
    for (int oh = 0; oh < conv_param->output_h_; oh++) {
      for (int ow = 0; ow < conv_param->output_w_; ow++) {
        for (int c = 0; c < conv_param->output_channel_; c++) {
          auto dst_offest = b * conv_param->output_h_ * conv_param->output_w_ * conv_param->output_channel_ +
                            oh * conv_param->output_w_ * conv_param->output_channel_ +
                            ow * conv_param->output_channel_ + c;
          for (int kh = 0; kh < conv_param->kernel_h_; kh++) {
            auto ih = oh * conv_param->stride_h_ + kh * conv_param->dilation_h_ - conv_param->pad_h_;
            if (ih >= 0 && ih < conv_param->input_h_) {
              for (int kw = 0; kw < conv_param->kernel_w_; kw++) {
                auto iw = ow * conv_param->stride_w_ + kw * conv_param->dilation_w_ - conv_param->pad_w_;
                if (iw >= 0 && iw < conv_param->input_w_) {
                  auto src_offest = b * conv_param->input_h_ * conv_param->input_w_ * conv_param->input_channel_ +
                                    ih * conv_param->input_w_ * conv_param->input_channel_ +
                                    iw * conv_param->input_channel_ + c;
                  auto weight_offest = kh * conv_param->kernel_w_ * conv_param->output_channel_ +
                                       kw * conv_param->output_channel_ + c;  // ic = gruop
                  //                  auto weight_offest =
                  //                    c * conv_param->kernel_h_ * conv_param->kernel_w_ + kh * conv_param->kernel_w_ +
                  //                    kw; // oc = group
                  output_data[dst_offest] += input_data[src_offest] * weight_data[weight_offest];
                }
              }
            }
          }
          output_data[dst_offest] += bias_data[c];
        }
      }
    }
  }
}
