/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "nnacl/fp32/conv_common_fp32.h"
#include <string.h>
#ifdef ENABLE_AVX
#include <x86intrin.h>
#endif
#include "nnacl/fp32/matmul_fp32.h"

// fp32 conv common
void ConvFp32(const float *input_data, float *packed_input, const float *packed_weight, const float *bias_data,
              float *col_major_input, float *output_data, int task_id, const ConvParameter *conv_param) {
  int out_channel = conv_param->output_channel_;
  int deep = conv_param->kernel_h_ * conv_param->kernel_w_ * conv_param->input_channel_;
  int output_count = conv_param->output_h_ * conv_param->output_w_;
#ifdef ENABLE_AVX
  const int cal_num = C6NUM;
#elif defined(ENABLE_SSE)
  const int cal_num = C4NUM;
#else
  const int cal_num = C12NUM;
#endif
  int output_tile_count = UP_DIV(output_count, cal_num);

  for (int b = 0; b < conv_param->input_batch_; b++) {
    int in_batch_offset = b * conv_param->input_channel_ * conv_param->input_h_ * conv_param->input_w_;
    int out_batch_offset = b * out_channel * output_count;
    for (int thread_id = task_id; thread_id < output_tile_count; thread_id += conv_param->thread_num_) {
      int start_index = thread_id * cal_num;
      int real_cal_num = (output_count - start_index) < cal_num ? (output_count - start_index) : cal_num;
      if (real_cal_num <= 0) {
        return;
      }
      float *gemm_input = packed_input + task_id * deep * cal_num;
      float *col_major_gemm_input = col_major_input + task_id * deep * cal_num;
      size_t packed_input_size = deep * cal_num * sizeof(float);
      memset(gemm_input, 0, packed_input_size);
      memset(col_major_gemm_input, 0, packed_input_size);
      Im2ColPackUnitFp32(input_data + in_batch_offset, conv_param, gemm_input, real_cal_num, start_index);

      int out_offset = thread_id * cal_num * out_channel + out_batch_offset;
      float *gemm_output = output_data + out_offset;
#ifdef ENABLE_AVX
      RowMajor2Col6Major(gemm_input, col_major_gemm_input, cal_num, deep);
#elif defined(ENABLE_SSE)
      RowMajor2Col4Major(gemm_input, col_major_gemm_input, cal_num, deep);
#else
      RowMajor2Col12Major(gemm_input, col_major_gemm_input, cal_num, deep);
#endif
      MatMulOpt(col_major_gemm_input, packed_weight, gemm_output, bias_data, conv_param->act_type_, deep, real_cal_num,
                out_channel, out_channel, OutType_Nhwc);
    }
  }
}

#ifdef ENABLE_AVX
void SWBorderPixel(float *dst, const float *src, const float *weight, const float *bias, int height, int width,
                   int in_kh_step, int in_kw_step, int kernel_h, int kernel_w, int ic_algin, bool is_relu,
                   bool is_relu6) {
  __m256 dst_data = _mm256_set1_ps(0.0f);
  const float *src_kh = src;
  for (int kh = 0; kh < height; kh++) {
    const float *src_kw = src_kh;
    for (int kw = 0; kw < width; kw++) {
      const float *src_ic = src_kw;
      for (int ic = 0; ic < ic_algin; ++ic) {
        __m256 weight_data = _mm256_loadu_ps(weight);
        dst_data += src_ic[ic] * weight_data;
        weight += C8NUM;
      }  // ic loop
      src_kw += in_kw_step;
    }  // kernel_w loop
    // sw in border must be add remainder weight size
    weight += (kernel_w - width) * C8NUM * ic_algin;
    src_kh += in_kh_step;
  }  // kernel_h loop
  // add bias and  relu
  if (bias != NULL) {
    dst_data += _mm256_loadu_ps(bias);
  }
  if (is_relu6) {
    dst_data = _mm256_min_ps(dst_data, _mm256_set1_ps(6.0f));
  }
  if (is_relu6 || is_relu) {
    dst_data = _mm256_max_ps(dst_data, _mm256_set1_ps(0.0f));
  }
  _mm256_storeu_ps(dst, dst_data);
}

void SWBorder(float *dst, const float *src, const float *weight, const float *bias, int top, int bottom, int left,
              int right, const ConvParameter *conv_param, const SlidingWindowParam *sliding) {
  bool relu = conv_param->act_type_ == ActType_Relu;
  bool relu6 = conv_param->act_type_ == ActType_Relu6;
  float *dst_h = dst + top * sliding->out_h_step_;
  for (int oh = top; oh < bottom; oh++) {
    int ih = oh * conv_param->stride_h_ - conv_param->pad_u_;
    int start_kh = MSMAX(0, UP_DIV(-ih, conv_param->dilation_h_));
    int end_kh = MSMIN(conv_param->kernel_h_, UP_DIV(conv_param->input_h_ - ih, conv_param->dilation_h_));
    const float *src_h = src + ih * sliding->in_h_step_;

    float *dst_kernel = dst_h + left * sliding->block_channel_;
    for (int ow = left; ow < right; ow++) {
      int iw = ow * conv_param->stride_w_ - conv_param->pad_l_;
      int start_kw = MSMAX(0, UP_DIV(-iw, conv_param->dilation_w_));
      int end_kw = MSMIN(conv_param->kernel_w_, UP_DIV(conv_param->input_w_ - iw, conv_param->dilation_w_));
      const float *src_w = src_h + iw * sliding->ic_align_;
      const float *src_kernel = src_w + start_kh * sliding->in_kh_step_ + start_kw * sliding->in_kw_step_;
      const float *weight_kernel = weight + (start_kh * conv_param->kernel_w_ + start_kw) * sliding->ic_align_ * C8NUM;

      SWBorderPixel(dst_kernel, src_kernel, weight_kernel, bias, end_kh - start_kh, end_kw - start_kw,
                    sliding->in_kh_step_, sliding->in_kw_step_, conv_param->kernel_h_, conv_param->kernel_w_,
                    sliding->ic_align_, relu, relu6);

      dst_kernel += sliding->block_channel_;
    }  // width loop
    dst_h += sliding->out_h_step_;
  }  // height loop
}

void SWCenter1(float *dst, const float *src, const float *weight, const float *bias, int height, int width,
               int kernel_h, int kernel_w, bool is_relu, bool is_relu6, SlidingWindowParam *sw_param) {
  int out_h_step = sw_param->out_h_step_;
  int oc_algin = sw_param->block_channel_;
  int ic_algin = sw_param->ic_align_;
  int in_sh_step = sw_param->in_sh_step_;
  int in_sw_step = sw_param->in_sw_step_;
  int in_kh_step = sw_param->in_kh_step_;
  int in_kw_step = sw_param->in_kw_step_;
  for (int oh = 0; oh < height; oh++) {
    float *dst_w = dst;
    const float *src_w = src;
    for (int ow = 0; ow < width; ow++) {
      __m256 dst_data = _mm256_set1_ps(0.0f);
      const float *weight_kernel = weight;
      const float *src_kh = src_w;
      for (int kh = 0; kh < kernel_h; kh++) {
        const float *src_kw = src_kh;
        for (int kw = 0; kw < kernel_w; kw++) {
          const float *src_ic = src_kw;
          for (int ic = 0; ic < ic_algin; ++ic) {
            __m256 weight_data = _mm256_loadu_ps(weight_kernel);
            dst_data += src_ic[ic] * weight_data;
            weight_kernel += C8NUM;
          }  // ic loop
          src_kw += in_kw_step;
        }  // kernel_w loop
        src_kh += in_kh_step;
      }  // kernel_h loop
      // add bias and relu
      if (bias != NULL) {
        dst_data += _mm256_loadu_ps(bias);
      }
      if (is_relu6) {
        dst_data = _mm256_min_ps(dst_data, _mm256_set1_ps(6.0f));
      }
      if (is_relu6 || is_relu) {
        dst_data = _mm256_max_ps(dst_data, _mm256_set1_ps(0.0f));
      }
      _mm256_storeu_ps(dst_w, dst_data);
      dst_w += oc_algin;
      src_w += in_sw_step;
    }  // dst_width loop
    dst += out_h_step;
    src += in_sh_step;
  }  // dst_height loop
}

// fp32 sliding window
void ConvSWFp32(const float *input_data, const float *packed_weight, const float *bias_data, float *output_data,
                int task_id, ConvParameter *conv_param, SlidingWindowParam *slidingWindow_param) {
  int oc_tile_ = C8NUM;
  bool relu = conv_param->act_type_ == ActType_Relu;
  bool relu6 = conv_param->act_type_ == ActType_Relu6;
  const float *src = input_data;
  float *dst = output_data;
  for (int b = 0; b < conv_param->output_batch_; b++) {
    for (int oc = task_id; oc < slidingWindow_param->c_block_; oc += conv_param->thread_num_) {
      const float *src_data = src;
      float *dst_data = dst + oc * oc_tile_;
      const float *weight = packed_weight + oc * slidingWindow_param->kernel_step_;
      const float *bias = NULL;
      if (bias_data != NULL) {
        bias = bias_data + oc * oc_tile_;
      }
      SWBorder(dst_data, src_data, weight, bias, 0, slidingWindow_param->top_, 0, conv_param->output_w_, conv_param,
               slidingWindow_param);
      SWBorder(dst_data, src_data, weight, bias, slidingWindow_param->bottom_, conv_param->output_h_, 0,
               conv_param->output_w_, conv_param, slidingWindow_param);
      SWBorder(dst_data, src_data, weight, bias, slidingWindow_param->top_, slidingWindow_param->bottom_, 0,
               slidingWindow_param->left_, conv_param, slidingWindow_param);
      SWBorder(dst_data, src_data, weight, bias, slidingWindow_param->top_, slidingWindow_param->bottom_,
               slidingWindow_param->right_, conv_param->output_w_, conv_param, slidingWindow_param);

      if (slidingWindow_param->right_ > slidingWindow_param->left_ &&
          slidingWindow_param->bottom_ > slidingWindow_param->top_) {
        int in_h_start = slidingWindow_param->top_ * conv_param->stride_h_ - conv_param->pad_u_;
        int in_w_start = slidingWindow_param->left_ * conv_param->stride_w_ - conv_param->pad_l_;
        const float *in_t =
          src_data + in_h_start * slidingWindow_param->in_h_step_ + in_w_start * slidingWindow_param->ic_align_;
        float *out_t = dst_data + slidingWindow_param->top_ * slidingWindow_param->out_h_step_ +
                       slidingWindow_param->left_ * slidingWindow_param->block_channel_;
        SWCenter(out_t, in_t, weight, bias, slidingWindow_param->bottom_ - slidingWindow_param->top_,
                 slidingWindow_param->right_ - slidingWindow_param->left_, conv_param->kernel_h_, conv_param->kernel_w_,
                 relu, relu6, slidingWindow_param);
      }
    }  // output C8 loop
    src += slidingWindow_param->in_step_;
    dst += slidingWindow_param->out_step_;
  }  // batch loop
}

void SWConvNx8Kernel(float *dst, const float *src, const float *weight, const float *bias, size_t kernel_h,
                     size_t kernel_w, size_t act_flag, size_t ow_block, size_t oc_algin, size_t ic_algin,
                     size_t in_kw_step, size_t in_kh_step, size_t in_sw_step) {
  __m256 dst_data[12];
  const float *src_kh[12];
  const float *src_kw[12];
  for (int i = 0; i < ow_block; ++i) {
    if (bias != NULL) {
      dst_data[i] = _mm256_loadu_ps(bias);
    } else {
      dst_data[i] = _mm256_set1_ps(0.0f);
    }
    src_kh[i] = src + i * in_sw_step;
    src_kw[i] = NULL;
  }
  const float *weight_kernel = weight;
  for (int kh = 0; kh < kernel_h; kh++) {
    for (int i = 0; i < ow_block; ++i) {
      src_kw[i] = src_kh[i];
    }
    for (int kw = 0; kw < kernel_w; kw++) {
      for (int ic = 0; ic < ic_algin; ++ic) {
        __m256 weight_data = _mm256_loadu_ps(weight_kernel);
        for (int i = 0; i < ow_block; ++i) {
          dst_data[i] += src_kw[i][ic] * weight_data;
        }
        weight_kernel += C8NUM;
      }  // ic loop
      for (int i = 0; i < ow_block; ++i) {
        src_kw[i] += in_kw_step;
      }
    }  // kernel_w loop
    for (int i = 0; i < ow_block; ++i) {
      src_kh[i] += in_kh_step;
    }
  }  // kernel_h loop
  // add bias and relu
  for (int i = 0; i < ow_block; ++i) {
    if (0x04 & act_flag) {  // relu6
      dst_data[i] = _mm256_min_ps(dst_data[i], _mm256_set1_ps(6.0f));
    }
    if (0x01 & act_flag) {  // relu
      dst_data[i] = _mm256_max_ps(dst_data[i], _mm256_set1_ps(0.0f));
    }
    _mm256_storeu_ps(dst + i * oc_algin, dst_data[i]);
  }
}

void SWCenter(float *dst, const float *src, const float *weight, const float *bias, int height, int width, int kernel_h,
              int kernel_w, bool is_relu, bool is_relu6, SlidingWindowParam *sw_param) {
  const int out_w[4] = {1, 4, 8, 12};
  int oc_algin = sw_param->block_channel_;
  int ic_algin = sw_param->ic_align_;
  int in_sw_step = sw_param->in_sw_step_;
  int in_kw_step = sw_param->in_kw_step_;
  int in_kh_step = sw_param->in_kh_step_;
  int act_flag = 0;
  if (is_relu6) {
    act_flag += 4;
  }
  if (is_relu || is_relu6) {
    act_flag += 1;
  }
  SWConvKernel kernel_fun[4] = {SWConv1x8Kernel, SWConv4x8Kernel, SWConvNx8Kernel, SWConv12x8Kernel};
  for (int oh = 0; oh < height; oh++) {
    float *dst_w = dst;
    const float *src_w = src;
    int ow_block = 0;
    int ow = 0;
    for (; ow < width; ow += ow_block) {
      ow_block = MSMIN(out_w[3], width - ow);
      ow_block = ow_block >> 2;
      kernel_fun[ow_block](dst_w, src_w, weight, bias, kernel_h, kernel_w, act_flag, ow_block, oc_algin, ic_algin,
                           in_kw_step, in_kh_step, in_sw_step);
      ow_block = out_w[ow_block];
      dst_w += ow_block * oc_algin;
      src_w += ow_block * in_sw_step;
    }  // dst_height loop
    dst += sw_param->out_h_step_;
    src += sw_param->in_sh_step_;
  }
}

void SWConv1x8Kernel(float *dst, const float *src, const float *weight, const float *bias, size_t kernel_h,
                     size_t kernel_w, size_t act_flag, size_t ow_block, size_t oc_algin, size_t ic_algin,
                     size_t in_kw_step, size_t in_kh_step, size_t in_sw_step) {
  __m256 dst_data;
  const float *src_kh = src;
  const float *src_kw = NULL;
  if (bias != NULL) {
    dst_data = _mm256_loadu_ps(bias);
  } else {
    dst_data = _mm256_set1_ps(0.0f);
  }
  const float *weight_kernel = weight;
  for (int kh = 0; kh < kernel_h; kh++) {
    src_kw = src_kh;
    for (int kw = 0; kw < kernel_w; kw++) {
      for (int ic = 0; ic < ic_algin; ++ic) {
        __m256 weight_data = _mm256_loadu_ps(weight_kernel);
        dst_data += src_kw[ic] * weight_data;
        weight_kernel += C8NUM;
      }  // ic loop
      src_kw += in_kw_step;
    }  // kernel_w loop
    src_kh += in_kh_step;
  }  // kernel_h loop
  // add bias and relu
  if (0x04 & act_flag) {  // relu6
    dst_data = _mm256_min_ps(dst_data, _mm256_set1_ps(6.0f));
  }
  if (0x01 & act_flag) {  // relu
    dst_data = _mm256_max_ps(dst_data, _mm256_set1_ps(0.0f));
  }
  _mm256_storeu_ps(dst, dst_data);
}
#endif

void SWConv4x8Kernel(float *dst, const float *src, const float *weight, const float *bias, size_t kernel_h,
                     size_t kernel_w, size_t act_flag, size_t ow_block, size_t oc_algin, size_t ic_algin,
                     size_t in_kw_step, size_t in_kh_step, size_t in_sw_step) {
  in_kh_step *= 4;
  in_sw_step *= 4;
  in_kw_step *= 4;
  size_t src_step = 3 * in_sw_step;
  float *dst_3 = dst + 3 * oc_algin;
  oc_algin *= 4;
  asm volatile(
    "cmpq $0, %2\n"
    "je 0f\n"
    "vmovups (%2), %%ymm0\n"
    "vmovups (%2), %%ymm1\n"
    "vmovups (%2), %%ymm2\n"
    "vmovups (%2), %%ymm3\n"
    "jmp 1f\n"
    "0:\n"
    "vxorps %%ymm0, %%ymm0, %%ymm0\n"
    "vxorps %%ymm1, %%ymm1, %%ymm1\n"
    "vxorps %%ymm2, %%ymm2, %%ymm2\n"
    "vxorps %%ymm3, %%ymm3, %%ymm3\n"
    "1:\n"              // LoopH
    "movq %4, %%rsi\n"  // width
    "movq %0, %%rcx\n"  // src_h
    "2:\n"              // LoopW
    "movq %%rcx, %%rdx\n"
    "movq %5, %%r12\n"  // ic_algin
    "3:\n"              // LoopIC
    "vmovups (%1), %%ymm12\n"
    "movq %%rdx, %%rax\n"
    "addq $32, %1\n"
    "vbroadcastss (%%rax), %%ymm13\n"
    "vbroadcastss (%%rax, %8), %%ymm14\n"
    "vbroadcastss (%%rax, %8, 2), %%ymm15\n"
    "vfmadd231ps %%ymm12, %%ymm13, %%ymm0\n"
    "vfmadd231ps %%ymm12, %%ymm14, %%ymm1\n"
    "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n"
    "addq %9, %%rax\n"
    "vbroadcastss (%%rax), %%ymm13\n"
    "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n"

    "addq $4, %%rdx\n"
    "dec %%r12\n"
    "jg 3b\n"

    "addq %6, %%rcx\n"  // in_kw_step
    "dec %%rsi\n"
    "jg 2b\n"

    "addq %7, %0\n"  // in_kh_step
    "dec %3\n"
    "jg 1b\n"
    :
    : "r"(src), "r"(weight), "r"(bias), "r"(kernel_h), "r"(kernel_w), "r"(ic_algin), "r"(in_kw_step), "r"(in_kh_step),
      "r"(in_sw_step), "r"(src_step)  //
    : "%rcx", "%rdx", "%rsi", "%r12", "%rax", "%ymm0", "%ymm1", "%ymm2", "%ymm3", "%ymm12", "%ymm13", "%ymm14",
      "%ymm15");

  asm volatile(
    "and $0x1, %0\n"
    "je 0f\n"
    // Relu
    "vxorps %%ymm12, %%ymm12, %%ymm12\n"
    "vmaxps %%ymm12, %%ymm0, %%ymm0\n"
    "vmaxps %%ymm12, %%ymm1, %%ymm1\n"
    "vmaxps %%ymm12, %%ymm2, %%ymm2\n"

    "and $0x4, %0\n"
    "je 0f\n"
    // relu6
    "movq $6, %%rax\n"
    "mov $0x40C00000, %%ecx\n"
    "vmovd %%ecx, %%xmm12\n"
    "vpermps %%ymm12, %%ymm14, %%ymm12\n"
    "vminps %%ymm12, %%ymm0, %%ymm0\n"
    "vminps %%ymm12, %%ymm1, %%ymm1\n"
    "vminps %%ymm12, %%ymm2, %%ymm2\n"
    "vminps %%ymm12, %%ymm3, %%ymm3\n"

    "0:\n"
    "vmovups %%ymm0, (%2)\n"  // dst_0
    "vmovups %%ymm1, (%2, %1)\n"
    "vmovups %%ymm2, (%2, %1, 2)\n"
    "vmovups %%ymm3, (%3)\n"  // dst_3
    :
    : "r"(act_flag), "r"(oc_algin), "r"(dst), "r"(dst_3)
    : "%rax", "%ecx", "%ymm0", "%ymm1", "%ymm2", "%ymm3", "%ymm4", "%ymm5", "%ymm6", "%ymm7", "%ymm8", "%ymm9",
      "%ymm10", "%ymm11", "%ymm12", "%ymm13", "%ymm14", "%ymm15");
}

void SWConv12x8Kernel(float *dst, const float *src, const float *weight, const float *bias, size_t kernel_h,
                      size_t kernel_w, size_t act_flag, size_t ow_block, size_t oc_algin, size_t ic_algin,
                      size_t in_kw_step, size_t in_kh_step, size_t in_sw_step) {
  in_kh_step *= 4;
  in_sw_step *= 4;
  in_kw_step *= 4;
  size_t src_step = 3 * in_sw_step;
  float *dst_3 = dst + 3 * oc_algin;
  float *dst_5 = dst + 5 * oc_algin;
  float *dst_9 = dst + 9 * oc_algin;
  oc_algin *= 4;
  asm volatile(
    "cmpq $0, %2\n"
    "je Zero\n"
    "vmovups (%2), %%ymm0\n"
    "vmovups (%2), %%ymm1\n"
    "vmovups (%2), %%ymm2\n"
    "vmovups (%2), %%ymm3\n"
    "vmovups (%2), %%ymm4\n"
    "vmovups (%2), %%ymm5\n"
    "vmovups (%2), %%ymm6\n"
    "vmovups (%2), %%ymm7\n"
    "vmovups (%2), %%ymm8\n"
    "vmovups (%2), %%ymm9\n"
    "vmovups (%2), %%ymm10\n"
    "vmovups (%2), %%ymm11\n"
    "jmp LoopH\n"
    "Zero:\n"
    "vxorps %%ymm0, %%ymm0, %%ymm0\n"
    "vxorps %%ymm1, %%ymm1, %%ymm1\n"
    "vxorps %%ymm2, %%ymm2, %%ymm2\n"
    "vxorps %%ymm3, %%ymm3, %%ymm3\n"
    "vxorps %%ymm4, %%ymm4, %%ymm4\n"
    "vxorps %%ymm5, %%ymm5, %%ymm5\n"
    "vxorps %%ymm6, %%ymm6, %%ymm6\n"
    "vxorps %%ymm7, %%ymm7, %%ymm7\n"
    "vxorps %%ymm8, %%ymm8, %%ymm8\n"
    "vxorps %%ymm9, %%ymm9, %%ymm9\n"
    "vxorps %%ymm10, %%ymm10, %%ymm10\n"
    "vxorps %%ymm11, %%ymm11, %%ymm11\n"
    "LoopH:\n"
    "movq %4, %%rsi\n"  // width
    "movq %0, %%rcx\n"  // src_h
    "LoopW:\n"
    "movq %%rcx, %%rdx\n"
    "movq %5, %%r12\n"  // ic_algin
    "LoopIC:\n"
    "vmovups (%1), %%ymm12\n"
    "movq %%rdx, %%rax\n"
    "addq $32, %1\n"
    "vbroadcastss (%%rax), %%ymm13\n"
    "vbroadcastss (%%rax, %8), %%ymm14\n"
    "vbroadcastss (%%rax, %8, 2), %%ymm15\n"
    "vfmadd231ps %%ymm12, %%ymm13, %%ymm0\n"
    "vfmadd231ps %%ymm12, %%ymm14, %%ymm1\n"
    "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n"
    "addq %9, %%rax\n"
    "vbroadcastss (%%rax), %%ymm13\n"
    "vbroadcastss (%%rax, %8), %%ymm14\n"
    "vbroadcastss (%%rax, %8, 2), %%ymm15\n"
    "vfmadd231ps %%ymm12, %%ymm13, %%ymm3\n"
    "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n"
    "vfmadd231ps %%ymm12, %%ymm15, %%ymm5\n"
    "addq %9, %%rax\n"
    "vbroadcastss (%%rax), %%ymm13\n"
    "vbroadcastss (%%rax, %8), %%ymm14\n"
    "vbroadcastss (%%rax, %8, 2), %%ymm15\n"
    "vfmadd231ps %%ymm12, %%ymm13, %%ymm6\n"
    "vfmadd231ps %%ymm12, %%ymm14, %%ymm7\n"
    "vfmadd231ps %%ymm12, %%ymm15, %%ymm8\n"
    "addq %9, %%rax\n"
    "vbroadcastss (%%rax), %%ymm13\n"
    "vbroadcastss (%%rax, %8), %%ymm14\n"
    "vbroadcastss (%%rax, %8, 2), %%ymm15\n"
    "vfmadd231ps %%ymm12, %%ymm13, %%ymm9\n"
    "vfmadd231ps %%ymm12, %%ymm14, %%ymm10\n"
    "vfmadd231ps %%ymm12, %%ymm15, %%ymm11\n"

    "addq $4, %%rdx\n"
    "dec %%r12\n"
    "jg LoopIC\n"

    "addq %6, %%rcx\n"  // in_kw_step
    "dec %%rsi\n"
    "jg LoopW\n"

    "addq %7, %0\n"  // in_kh_step
    "dec %3\n"
    "jg LoopH\n"
    :
    : "r"(src), "r"(weight), "r"(bias), "r"(kernel_h), "r"(kernel_w), "r"(ic_algin), "r"(in_kw_step), "r"(in_kh_step),
      "r"(in_sw_step), "r"(src_step)  //
    : "%rcx", "%rdx", "%rsi", "%r12", "%rax", "%ymm0", "%ymm1", "%ymm2", "%ymm3", "%ymm4", "%ymm5", "%ymm6", "%ymm7",
      "%ymm8", "%ymm9", "%ymm10", "%ymm11", "%ymm12", "%ymm13", "%ymm14", "%ymm15");

  asm volatile(
    "and $0x1, %0\n"
    "je Write\n"
    // Relu
    "vxorps %%ymm12, %%ymm12, %%ymm12\n"
    "vmaxps %%ymm12, %%ymm0, %%ymm0\n"
    "vmaxps %%ymm12, %%ymm1, %%ymm1\n"
    "vmaxps %%ymm12, %%ymm2, %%ymm2\n"
    "vmaxps %%ymm12, %%ymm3, %%ymm3\n"
    "vmaxps %%ymm12, %%ymm4, %%ymm4\n"
    "vmaxps %%ymm12, %%ymm5, %%ymm5\n"
    "vmaxps %%ymm12, %%ymm6, %%ymm6\n"
    "vmaxps %%ymm12, %%ymm7, %%ymm7\n"
    "vmaxps %%ymm12, %%ymm8, %%ymm8\n"
    "vmaxps %%ymm12, %%ymm9, %%ymm9\n"
    "vmaxps %%ymm12, %%ymm10, %%ymm10\n"
    "vmaxps %%ymm12, %%ymm11, %%ymm11\n"

    "and $0x4, %0\n"
    "je Write\n"
    // relu6
    "movq $6, %%rax\n"
    "mov $0x40C00000, %%ecx\n"
    "vmovd %%ecx, %%xmm12\n"
    "vpermps %%ymm12, %%ymm14, %%ymm12\n"
    "vminps %%ymm12, %%ymm0, %%ymm0\n"
    "vminps %%ymm12, %%ymm1, %%ymm1\n"
    "vminps %%ymm12, %%ymm2, %%ymm2\n"
    "vminps %%ymm12, %%ymm3, %%ymm3\n"
    "vminps %%ymm12, %%ymm4, %%ymm4\n"
    "vminps %%ymm12, %%ymm5, %%ymm5\n"
    "vminps %%ymm12, %%ymm6, %%ymm6\n"
    "vminps %%ymm12, %%ymm7, %%ymm7\n"
    "vminps %%ymm12, %%ymm8, %%ymm8\n"
    "vminps %%ymm12, %%ymm9, %%ymm9\n"
    "vminps %%ymm12, %%ymm10, %%ymm10\n"
    "vminps %%ymm12, %%ymm11, %%ymm11\n"

    "Write:\n"
    "vmovups %%ymm0, (%2)\n"  // dst_0
    "vmovups %%ymm1, (%2, %1)\n"
    "vmovups %%ymm2, (%2, %1, 2)\n"
    "vmovups %%ymm3, (%3)\n"  // dst_3
    "vmovups %%ymm4, (%2, %1, 4)\n"
    "vmovups %%ymm5, (%4)\n"  // dst_5
    "vmovups %%ymm6, (%4, %1, 1)\n"
    "vmovups %%ymm7, (%4, %1, 2)\n"
    "vmovups %%ymm8, (%2, %1, 8)\n"
    "vmovups %%ymm9, (%5)\n"  // dst_9
    "vmovups %%ymm10, (%5, %1, 1)\n"
    "vmovups %%ymm11, (%5, %1, 2)\n"
    :
    : "r"(act_flag), "r"(oc_algin), "r"(dst), "r"(dst_3), "r"(dst_5), "r"(dst_9)
    : "%rax", "%ecx", "%ymm0", "%ymm1", "%ymm2", "%ymm3", "%ymm4", "%ymm5", "%ymm6", "%ymm7", "%ymm8", "%ymm9",
      "%ymm10", "%ymm11", "%ymm12", "%ymm13", "%ymm14", "%ymm15");
}