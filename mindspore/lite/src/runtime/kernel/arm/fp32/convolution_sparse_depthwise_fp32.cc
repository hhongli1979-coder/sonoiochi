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

#include "src/runtime/kernel/arm/fp32/convolution_sparse_depthwise_fp32.h"
#include <algorithm>
#include <limits>
#include "src/runtime/runtime_api.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_MEMORY_FAILED;
using mindspore::lite::RET_OK;

static uint8_t len[256] = {0};

#ifndef ENABLE_ARM32
#ifdef ENABLE_ARM
#include <arm_neon.h>
static const float32x4_t zero_4 = vdupq_n_f32(0.0f);
static uint8x16_t mask0[256];
static const int32x4_t shift = {0, 1, 2, 3};
#else
#include <immintrin.h>
static __m128i mask0[256];
#endif

static inline int CopyMaskedChannels(uint16_t* idx_array, uint16_t in_ch, unsigned int mask) {
#ifdef ENABLE_ARM
  static const uint16_t __attribute__((aligned(16))) data[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  const uint16x8_t chs = vdupq_n_u16(in_ch);
  const uint16x8_t tbl = vaddq_u16(vld1q_u16(data), chs);
  vst1q_u16(idx_array, vqtbl1q_s8(tbl, mask0[mask]));
#else
  const __m128i idx = _mm_set_epi16(in_ch + 7, in_ch + 6, in_ch + 5, in_ch + 4, in_ch + 3, in_ch + 2, in_ch + 1, in_ch);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(idx_array), _mm_shuffle_epi8(idx, mask0[mask]));
#endif
  return len[mask];
}
#endif

static void InitLut() {
  int j;
  for (int i = 0; i < 256; i++) {
    unsigned char *t = (unsigned char *)&mask0[i];
    int idx = 0;
    len[i] = 0;
    for (j = 0; j < 8; j++) {
      if ((i & (0x1 << j)) != 0) {
        len[i]++;
        t[idx++] = 2 * j;
        t[idx++] = 2 * j + 1;
      }
    }
    for (j = idx; j < 16; j++) {
      t[j] = 0x8f;
    }
  }
}

static inline int get_out_loc(int h, int w, int idx, const ConvParameter &cp) {
  return (cp.output_channel_ * ((h + cp.pad_u_ - idx / cp.kernel_h_) * cp.output_w_ +
          (w + cp.pad_l_ - idx % cp.kernel_w_)));
}

static inline int store_non_zeros(const float *it, uint16_t *it_idx, int max_in_channel) {
  int nnz = 0;
  int in_chann = 0;
#ifndef ENABLE_ARM32
  for (; in_chann <= max_in_channel-8; in_chann+=8) {
#ifdef ENABLE_ARM
    const float32x4_t inp = vld1q_f32(it + in_chann);
    const float32x4_t msk = vmvnq_u32(vceqq_f32(inp, zero_4));
    const uint32x4_t tmp = vshrq_n_u32(msk, 31);
    const uint32_t p = vaddvq_u32(vshlq_u32(tmp, shift));
    const float32x4_t inp2 = vld1q_f32(it + in_chann + 4);
    const float32x4_t msk2 = vmvnq_u32(vceqq_f32(inp2, zero_4));
    const uint32x4_t tmp2 = vshrq_n_u32(msk2, 31);
    const uint32_t p2 = vaddvq_u32(vshlq_u32(tmp2, shift));
#else
    const __m128 inp = _mm_loadu_ps(it + in_chann);
    const __m128 inp2 = _mm_loadu_ps(it + in_chann + 4);
    const __m128 msk = _mm_cmpneq_ps(inp, _mm_setzero_ps());
    const __m128 msk2 = _mm_cmpneq_ps(inp2, _mm_setzero_ps());
    const uint32_t p = _mm_movemask_ps(msk);
    const uint32_t p2 = _mm_movemask_ps(msk2);
#endif
    const unsigned int mask = ((p2 << 4) | p);
    nnz += CopyMaskedChannels(&it_idx[nnz], in_chann, mask);
  }
#endif
  for (; in_chann < max_in_channel; in_chann++) {
    if (it[in_chann] != 0.0) {
      it_idx[nnz++] = in_chann;
    }
  }
  return nnz;
}

static inline void convolve_center_pixel(int h, int w, const float *it, const float *wt, float *ot,
                                         const ConvParameter &cp) {
  uint16_t it_idx[cp.input_channel_];
  int nnz = store_non_zeros(it, it_idx, cp.input_channel_);

  int kernel_size = cp.kernel_w_ * cp.kernel_h_;
  for (int nz_it = 0; nz_it < nnz; ++nz_it) {
    const uint16_t ch_idx = it_idx[nz_it];
    const float v =  *(it + ch_idx);
#if ENABLE_ARM32
    for (int i = 0; i < 9; ++i) {
      ot[ch_idx + get_out_loc(h, w, i, cp)]+= v * wt[ch_idx * kernel_size + i];
    }
#else
    const float *wt_loc = wt + (ch_idx * kernel_size);
    float res[8] = { 0.0 };

#ifdef ENABLE_ARM
    float32x4_t vv = vdupq_n_f32(v);
    float32x4_t ww_lo = vld1q_f32(wt_loc);
    float32x4_t ww_hi = vld1q_f32(wt_loc + 4);
    vst1q_f32(res, vmlaq_f32(zero_4, ww_lo, vv));
    vst1q_f32(res + 4, vmlaq_f32(zero_4, ww_hi, vv));
#else
    const __m128 vv = _mm_set1_ps(v);
    __m128 ww_lo  = _mm_loadu_ps(wt_loc);
    __m128 ww_hi  = _mm_loadu_ps(wt_loc + 4);
    _mm_storeu_ps(res, _mm_mul_ps(ww_lo, vv));
    _mm_storeu_ps(res+4, _mm_mul_ps(ww_hi, vv));
#endif

    // There are 9 output channels we should update around a central pixel. 8 we do in an intrinsic fashion.
    for (int i = 0; i < 8; ++i) {
      ot[ch_idx + get_out_loc(h, w, i, cp)]+= res[i];
    }
    // Update last pixel
    ot[ch_idx + get_out_loc(h, w, 8, cp)] += v * wt[ch_idx * kernel_size + 8];
#endif
  }
}

static inline void convolve_corner_pixel(int h, int w, const float *it, const float *wt, float *ot, int corner,
                                         const ConvParameter &cp) {
  static const int four_corners[4][4] = {{0, 1, 3, 4}, {1, 2, 4, 5}, {3, 4, 6, 7}, {4, 5, 7, 8}};
  const int *locs = four_corners[corner];
  uint16_t it_idx[cp.input_channel_];
  int nnz = store_non_zeros(it, it_idx, cp.input_channel_);

  int kernel_size = cp.kernel_w_ * cp.kernel_h_;
  for (int nz_it = 0; nz_it < nnz; ++nz_it) {
    const uint16_t ch_idx = it_idx[nz_it];
    const float v = *(it + ch_idx);
    const uint16_t wt_loc = ch_idx * kernel_size;
    ot[ch_idx + get_out_loc(h, w, locs[0], cp)] += v * wt[wt_loc + locs[0]];
    ot[ch_idx + get_out_loc(h, w, locs[1], cp)] += v * wt[wt_loc + locs[1]];
    ot[ch_idx + get_out_loc(h, w, locs[2], cp)] += v * wt[wt_loc + locs[2]];
    ot[ch_idx + get_out_loc(h, w, locs[3], cp)] += v * wt[wt_loc + locs[3]];
  }
}

static inline void convolve_edges(int h, int w, const float* it, const float* wt, float* ot, int edge,
                                  const ConvParameter &cp) {
  static const int four_edges[4][6] = {{0, 1, 2, 3, 4, 5}, {3, 4, 5, 6, 7, 8}, {0, 1, 3, 4, 6, 7}, {1, 2, 4, 5, 7, 8}};
  const int *locs = four_edges[edge];
  uint16_t it_idx[cp.input_channel_];
  int nnz = store_non_zeros(it, it_idx, cp.input_channel_);
  int kernel_size = cp.kernel_w_ * cp.kernel_h_;

  for (int nz_it = 0; nz_it < nnz; ++nz_it) {
    const uint16_t ch_idx = it_idx[nz_it];
    const float v = *(it + ch_idx);
    const uint16_t wt_loc = ch_idx * kernel_size;
    ot[ch_idx + get_out_loc(h, w, locs[0], cp)] += v * wt[wt_loc + locs[0]];
    ot[ch_idx + get_out_loc(h, w, locs[1], cp)] += v * wt[wt_loc + locs[1]];
    ot[ch_idx + get_out_loc(h, w, locs[2], cp)] += v * wt[wt_loc + locs[2]];
    ot[ch_idx + get_out_loc(h, w, locs[3], cp)] += v * wt[wt_loc + locs[3]];
    ot[ch_idx + get_out_loc(h, w, locs[4], cp)] += v * wt[wt_loc + locs[4]];
    ot[ch_idx + get_out_loc(h, w, locs[5], cp)] += v * wt[wt_loc + locs[5]];
  }
}

namespace mindspore::kernel {

void ConvolutionSparseDepthwiseCPUKernel::ConvSparseImplementation() {
  const float* it = reinterpret_cast<const float *>(in_tensors_.at(0)->data_c());
  float* ot = reinterpret_cast<float *>(out_tensors_.at(0)->MutableData());
  std::fill(ot, ot + out_tensors_.at(0)->ElementsNum(), 0.0);
  const int single_data_isize = conv_param_->input_channel_ * conv_param_->input_w_ * conv_param_->input_h_;
  const int single_data_osize = conv_param_->output_channel_ * conv_param_->output_w_ * conv_param_->output_h_;
  const int h_start_idx = std::max(conv_param_->kernel_h_ - 1 - conv_param_->pad_u_, 0);
  const int w_start_idx = std::max(conv_param_->kernel_w_ - 1 - conv_param_->pad_l_, 0);
  const int w_end_idx = conv_param_->input_w_ - w_start_idx;
  const int h_end_idx = conv_param_->input_h_ - h_start_idx;
  const int full_row = h_end_idx * conv_param_->input_w_;
  int in_loc = 0;

#if DEBUG
  std::cout << "weight_ptr_:";
  for (int i=0; i < 27; i++) std::cout << weight_ptr_[i] << " ";
  std::cout << std::endl;
#endif

  for (int b = 0; b < in_tensors_.at(0)->Batch(); b++) {
    const int b_in_start = b * single_data_isize;
    const int b_out_start = b * single_data_osize;

    // Convolve the four corners
    in_loc = b_in_start;
    convolve_corner_pixel(0, 0, &it[in_loc], weight_ptr_, &ot[b_out_start], 0, *conv_param_);

    //in_loc = b_in_start + conv_param_->input_w_ * conv_param_->input_channel_;
    in_loc = b_in_start + w_end_idx * conv_param_->input_channel_;
    convolve_corner_pixel(0, w_end_idx, &it[in_loc], weight_ptr_, &ot[b_out_start], 1, *conv_param_);

    in_loc = b_in_start + (h_end_idx * conv_param_->input_w_) * conv_param_->input_channel_;
    convolve_corner_pixel(h_end_idx, 0, &it[in_loc], weight_ptr_, &ot[b_out_start], 2, *conv_param_);

    in_loc = b_in_start + (h_end_idx * conv_param_->input_w_ + w_end_idx) * conv_param_->input_channel_;
    convolve_corner_pixel(h_end_idx, w_end_idx, &it[in_loc], weight_ptr_, &ot[b_out_start], 3, *conv_param_);

#if DEBUG
    float total = 0.0;
    for (int i=0; i < single_data_isize; i++) total += ot[b_out_start + i];
    std::cout << "Output 0 " << total << " " << b << ":";
    for (int i=0; i < 27; i++) std::cout << ot[b_out_start + i] << " ";
    std::cout << std::endl;
#endif

    // Iterate the four edges
    for (int w = w_start_idx; w < w_end_idx; ++w) {
      in_loc = b_in_start + w * conv_param_->input_channel_;
      convolve_edges(0, w, &it[in_loc], weight_ptr_, &ot[b_out_start], 0, *conv_param_);

      in_loc = b_in_start + (full_row + w) * conv_param_->input_channel_;
      convolve_edges(h_end_idx, w, &it[in_loc], weight_ptr_, &ot[b_out_start], 1, *conv_param_);
    }

    for (int h = h_start_idx; h < h_end_idx; ++h) {
      const int row = h * conv_param_->input_w_;

      in_loc = b_in_start + row * conv_param_->input_channel_;
      convolve_edges(h , 0, &it[in_loc], weight_ptr_, &ot[b_out_start], 2, *conv_param_);

      in_loc = b_in_start + (row + w_end_idx) * conv_param_->input_channel_;
      convolve_edges(h, w_end_idx, &it[in_loc], weight_ptr_, &ot[b_out_start], 3, *conv_param_);
    }

#if DEBUG
    total = 0.0;
    for (int i=0; i < single_data_isize; i++) total += ot[b_out_start + i];
    std::cout << "Output 1 " << total << " " << b << ":";
    for (int i=0; i < 27; i++) std::cout << ot[b_out_start + i] << " ";
    std::cout << std::endl;
#endif

    // iterating all the pixels in the middle of the image
    for (int h = h_start_idx; h < h_end_idx; ++h) {
      const int row = h * conv_param_->input_w_;
      for (int w = w_start_idx; w < w_end_idx; ++w) {
	in_loc = b_in_start + (row + w) * conv_param_->input_channel_;
        convolve_center_pixel(h, w, &it[in_loc], weight_ptr_, &ot[b_out_start], *conv_param_);
      }
    }

#if DEBUG
    total = 0.0;
    for (int i=0; i < single_data_isize; i++) total += ot[b_out_start + i];
    std::cout << "Output 2 " << total << " " << b << ":";
    for (int i=0; i < 27; i++) std::cout << ot[b_out_start + i] << " ";
    std::cout << std::endl;
#endif
  
  }

}


ConvolutionSparseDepthwiseCPUKernel::~ConvolutionSparseDepthwiseCPUKernel() {
}


int ConvolutionSparseDepthwiseCPUKernel::ReSize() {
  return ConvolutionBaseCPUKernel::Init();
}


int ConvolutionSparseDepthwiseCPUKernel::InitConvBiasWeight() {
  // init weight: k, h, w, c; k == group == output_channel, c == 1
  auto weight_tensor = in_tensors_.at(kWeightIndex);
  int channel = weight_tensor->Batch();

  bias_data_ = reinterpret_cast<float *>(malloc(channel * sizeof(float)));
  if (bias_data_ == nullptr) {
    MS_LOG(ERROR) << "Malloc buffer failed.";
    return RET_ERROR;
  }

  memset(bias_data_, 0, channel * sizeof(float));
  if (in_tensors_.size() == kInputSize2) {
    auto bias_tensor = in_tensors_[kBiasIndex];
    auto ori_bias = reinterpret_cast<float *>(bias_tensor->MutableData());
    memcpy(bias_data_, ori_bias, bias_tensor->ElementsNum() * sizeof(float));
  }

  PackWeight();
  if (len[1] == 0) {
    InitLut();
  }
  return RET_OK;
}

int ConvolutionSparseDepthwiseCPUKernel::InitConvParam() {
  return RET_OK;
}

int ConvolutionSparseDepthwiseCPUKernel::Init() {
#ifdef ENABLE_AVX
  row_tile_ = C6NUM;
  col_tile_ = C16NUM;
#elif defined(ENABLE_SSE)
  row_tile_ = C4NUM;
  col_tile_ = C8NUM;
#elif defined(ENABLE_ARM32)
  row_tile_ = C12NUM;
  col_tile_ = C4NUM;
#else
  row_tile_ = C12NUM;
  col_tile_ = C8NUM;
#endif
  int error_code = InitConvBiasWeight();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Convolution init weight and bias failed.";
    return error_code;
  }
  return ReSize();
}

int ConvolutionSparseDepthwiseCPUKernel::Run() {
  if (IsTrain() && is_trainable()) {
    PackWeight();
  }
  ConvSparseImplementation();
  return RET_OK;
}

void ConvolutionSparseDepthwiseCPUKernel::PackWeight() {
  if (weight_ptr_ == nullptr) {
    auto filter_tensor = in_tensors_.at(kWeightIndex);
    weight_ptr_ = reinterpret_cast<float *>(filter_tensor->data_c());
  }

#if DEBUG
  auto filter_tensor = in_tensors_.at(kWeightIndex);
  std::cout << "PackWeight weight_ptr_:";
  for (int i=0; i < filter_tensor->ElementsNum(); i++) std::cout << weight_ptr_[i] << " ";
  std::cout << std::endl;
#endif
}

int ConvolutionSparseDepthwiseCPUKernel::Eval() {
  InnerKernel::Eval();
  if (is_trainable()) {
    PackWeight();
  }
  return RET_OK;
}

}  // namespace mindspore::kernel
