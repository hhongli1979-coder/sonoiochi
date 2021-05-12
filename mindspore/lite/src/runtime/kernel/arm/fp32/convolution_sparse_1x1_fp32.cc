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

#include "src/runtime/kernel/arm/fp32/convolution_sparse_1x1_fp32.h"
#include "src/runtime/runtime_api.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_MEMORY_FAILED;
using mindspore::lite::RET_OK;

static uint8_t len[256] = {0};

#ifdef ENABLE_ARM
#include <arm_neon.h>
  static const float32x4_t zero_4 = vdupq_n_f32(0.0f);
  static const int32x4_t shift = {0, 1, 2, 3};
  static uint8x16_t mask0[256];
#else
#include <immintrin.h>
  static __m128i mask0[256];
#endif

static inline int CopyMaskedChannels(uint16_t* idx_array, uint16_t in_ch, unsigned int mask) {
#ifdef ENABLE_ARM
#ifndef ENABLE_ARM32
  static const uint16_t __attribute__((aligned(16))) data[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  const uint16x8_t chs = vdupq_n_u16(in_ch);
  const uint16x8_t tbl = vaddq_u16(vld1q_u16(data), chs);
  vst1q_u16(idx_array, vqtbl1q_s8(tbl, mask0[mask]));
#endif
#else
  const __m128i idx = _mm_set_epi16(in_ch + 7, in_ch + 6, in_ch + 5, in_ch + 4, in_ch + 3, in_ch + 2, in_ch + 1, in_ch);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(idx_array), _mm_shuffle_epi8(idx, mask0[mask]));
#endif
  return len[mask];
}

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

namespace mindspore::kernel {

void ConvolutionSparse1x1CPUKernel::ConvSparseImplementation() {
  const float* it = reinterpret_cast<const float *>(in_tensors_.at(0)->data_c());
  float* ot = reinterpret_cast<float *>(out_tensors_.at(0)->MutableData());
  std::fill(ot, ot + out_tensors_.at(0)->ElementsNum(), 0.0);
  uint16_t it_idx[matmul_param_->deep_];
  int single_data_isize = matmul_param_->row_ * matmul_param_->deep_;
  int single_data_osize = matmul_param_->row_ * matmul_param_->col_;
  for (int b = 0; b < in_tensors_.at(0)->Batch(); b++) {
    int in_loc = b * single_data_isize;
    int out_loc = b * single_data_osize;
    std::cout << "running ConvolutionSparse1x1CPUKernel on batch " << b << std::endl;
    for (int spat_ix = 0; spat_ix < matmul_param_->row_; ++spat_ix) {
#ifdef ENABLE_ARM
      float* ot_ptr_loc = ot + out_loc;
#endif
      uint16_t nnz = 0;
      int in_chann = 0;
#if ENABLE_ARM32
      unsigned int mask = 0;
      for (; in_chann < matmul_param_->deep_; ++in_chann) {
        if (it[in_loc + in_chann] != 0.0) {
          it_idx[nnz++] = in_chann;
          mask |= 0x1 << (in_chann %8);
        }
        if ((in_chann + 1)%8 == 0) {
          std::cout << "mask is " << mask << std::endl;
          mask = 0;
        }
      }
#else
      for (; in_chann <= matmul_param_->deep_ - 8; in_chann+=8) {
#ifdef ENABLE_ARM
        const float32x4_t inp = vld1q_f32(it + in_loc + in_chann);
        const float32x4_t msk = vmvnq_u32(vceqq_f32(inp, zero_4));
        const uint32x4_t tmp = vshrq_n_u32(msk, 31);
        const uint32_t p = vaddvq_u32(vshlq_u32(tmp, shift));
        const float32x4_t inp2 = vld1q_f32(it + in_loc + in_chann + 4);
        const float32x4_t msk2 = vmvnq_u32(vceqq_f32(inp2, zero_4));
        const uint32x4_t tmp2 = vshrq_n_u32(msk2, 31);
        const uint32_t p2 = vaddvq_u32(vshlq_u32(tmp2, shift));
#else
        const __m128 inp = _mm_loadu_ps(&it[in_loc + in_chann]);
        const __m128 inp2 = _mm_loadu_ps(&it[in_loc + in_chann + 4]);
        const __m128 msk = _mm_cmpneq_ps(inp, _mm_setzero_ps());
        const __m128 msk2 = _mm_cmpneq_ps(inp2, _mm_setzero_ps());
        const uint32_t p = _mm_movemask_ps(msk);
        const uint32_t p2 = _mm_movemask_ps(msk2);
#endif
        const unsigned int mask = ((p2<<4)|p);
        //std::cout << "mask is " << mask << std::endl;
        nnz += CopyMaskedChannels(&it_idx[nnz], in_chann, mask);
      }
      if (in_chann < matmul_param_->deep_) {  // there are matmul_param_->deep_ %8 additional channels
        unsigned int mask = 0;
        unsigned int bit = 1;
        for (int idx = in_chann; idx < matmul_param_->deep_; idx++) {
          if (it[in_loc + idx] != 0.0) {
            mask |= bit;
          }
          bit = bit << 1;
        }
        //std::cout << "mask is " << mask << std::endl;
        if (mask > 0) {
          nnz += CopyMaskedChannels(&it_idx[nnz], in_chann, mask);
        }
      }
#endif
      for (int nz_it = 0; nz_it < nnz; ++nz_it) {
        uint16_t ch_idx = it_idx[nz_it];
        //std::cout << "ch_idx is " << ch_idx << std::endl;
        int out_chann = 0;
        const int channel_in_start = ch_idx * matmul_param_->col_;
#ifdef ENABLE_ARM
        float32x4_t v = vdupq_n_f32(it[in_loc + ch_idx]);
        for (; out_chann <= matmul_param_->col_ - 4; out_chann += 4) {
          float32x4_t w = vld1q_f32(t_weight_ptr_ + channel_in_start + out_chann);
          float32x4_t o = vld1q_f32(ot_ptr_loc + out_chann);
          vst1q_f32(ot_ptr_loc + out_chann, vmlaq_f32(o, w, v));
        }
#else
        __m128 v = _mm_set1_ps(it[in_loc + ch_idx]);
        for (; out_chann <= matmul_param_->col_ - 4; out_chann += 4) {
          __m128 w = _mm_loadu_ps(&t_weight_ptr_[channel_in_start + out_chann]);
          __m128 o = _mm_loadu_ps(&ot[out_loc + out_chann]);
          _mm_storeu_ps(&ot[out_loc + out_chann], o + v*w);
        }
#endif
        for (; out_chann < matmul_param_->col_; out_chann++) {
          ot[out_loc + out_chann] += it[in_loc + ch_idx] * t_weight_ptr_[channel_in_start + out_chann];
        }
      }
      in_loc += matmul_param_->deep_;
      out_loc += matmul_param_->col_;
    }
  }
  for (int i = 0; i < out_tensors_.at(0)->ElementsNum(); i++) {
    std::cout << i << ": " << ot[i] << std::endl;
  }
}


ConvolutionSparse1x1CPUKernel::~ConvolutionSparse1x1CPUKernel() {
  FreeTmpBuffer();
  if (t_weight_ptr_ != nullptr) {
    free(t_weight_ptr_);
    t_weight_ptr_ = nullptr;
  }
  if (weight_ptr_ != nullptr) {
    free(weight_ptr_);
    weight_ptr_ = nullptr;
  }
  if (matmul_param_ != nullptr) {
    delete matmul_param_;
    matmul_param_ = nullptr;
  }
}

void ConvolutionSparse1x1CPUKernel::FreeTmpBuffer() {
  if (pre_trans_input_ && input_ptr_ != nullptr) {
    free(input_ptr_);
    input_ptr_ = nullptr;
  }
  return;
}

int ConvolutionSparse1x1CPUKernel::ReSize() {
  FreeTmpBuffer();
  auto error_code = ConvolutionBaseCPUKernel::Init();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "conv base init failed.";
    return error_code;
  }
  InitConv1x1MatmulParam();
  error_code = InitConv1x1Param();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Convolution base init failed.";
    return error_code;
  }
  return RET_OK;
}

void ConvolutionSparse1x1CPUKernel::InitConv1x1MatmulParam() {
  matmul_param_->row_ = conv_param_->output_h_ * conv_param_->output_w_;
  matmul_param_->col_ = conv_param_->output_channel_;
  matmul_param_->deep_ = conv_param_->input_channel_;
  matmul_param_->row_align_ = UP_ROUND(matmul_param_->row_, row_tile_);
  matmul_param_->col_align_ = UP_ROUND(matmul_param_->col_, col_tile_);
  matmul_param_->act_type_ = conv_param_->act_type_;
  return;
}

int ConvolutionSparse1x1CPUKernel::InitConv1x1BiasWeight() {
  auto filter_tensor = in_tensors_.at(kWeightIndex);
  auto input_channel = filter_tensor->Channel();
  auto output_channel = filter_tensor->Batch();

  if (in_tensors_.size() == 3) {
    int size = UP_ROUND(output_channel, col_tile_) * sizeof(float);
    int weight_size = output_channel * sizeof(float);
    bias_data_ = malloc(size);
    if (bias_data_ == nullptr) {
      MS_LOG(ERROR) << "Conv1x1 Malloc bias_ptr_ error!";
      return RET_ERROR;
    }
    memcpy(bias_data_, origin_bias_, weight_size);
    memset(reinterpret_cast<char *>(bias_data_) + weight_size, 0, size - weight_size);
  }

  int size = input_channel * UP_ROUND(output_channel, col_tile_) * sizeof(float);
  weight_ptr_ = reinterpret_cast<float *>(malloc(size));
  t_weight_ptr_ = reinterpret_cast<float *>(malloc(filter_tensor->Size()));
  if (t_weight_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc t_weight_ptr_ error!";
    return RET_ERROR;
  }

  PackWeight();
  if (len[1] == 0) {
    InitLut();
  }
  return RET_OK;
}

int ConvolutionSparse1x1CPUKernel::InitConv1x1Param() {
  if ((matmul_param_->row_ > (row_tile_ * op_parameter_->thread_num_)) && (matmul_param_->row_ > matmul_param_->col_)) {
    multi_thread_by_hw_ = true;
    thread_count_ = MSMIN(op_parameter_->thread_num_, UP_DIV(matmul_param_->row_, row_tile_));
    thread_stride_ = UP_DIV(UP_DIV(matmul_param_->row_, row_tile_), thread_count_) * row_tile_;
  } else {
    multi_thread_by_hw_ = false;
    thread_count_ = MSMIN(op_parameter_->thread_num_, UP_DIV(matmul_param_->col_, col_tile_));
    thread_stride_ = UP_DIV(UP_DIV(matmul_param_->col_, col_tile_), thread_count_) * col_tile_;
  }

  pre_trans_input_ = (conv_param_->pad_u_ != 0 || conv_param_->pad_l_ != 0 || conv_param_->stride_h_ != 1 ||
                      conv_param_->stride_w_ != 1);
  if (pre_trans_input_) {
    input_ptr_ = reinterpret_cast<float *>(malloc(matmul_param_->row_ * matmul_param_->deep_ * sizeof(float)));
    if (input_ptr_ == nullptr) {
      MS_LOG(ERROR) << "Conv1x1 Malloc input_ptr_ error!";
      return RET_MEMORY_FAILED;
    }
    memset(input_ptr_, 0, matmul_param_->row_ * matmul_param_->deep_ * sizeof(float));
  }

  return RET_OK;
}

int ConvolutionSparse1x1CPUKernel::Init() {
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
  matmul_param_ = new (std::nothrow) MatMulParameter;
  if (matmul_param_ == nullptr) {
    MS_LOG(ERROR) << "Memory allocation failed";
    return RET_ERROR;
  }
  int error_code = InitConv1x1BiasWeight();
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Convolution1x1 init weight and bias failed.";
    return error_code;
  }
  return RET_OK;
}

void ConvolutionSparse1x1CPUKernel::PackMatmulInput(const float *src_ptr, float *dst_ptr, int row, int col) {
#if ENABLE_AVX
  RowMajor2Col6Major(src_ptr, dst_ptr, row, col);
#elif defined(ENABLE_SSE)
  RowMajor2Col4Major(src_ptr, dst_ptr, row, col);
#else
  RowMajor2Col12Major(src_ptr, dst_ptr, row, col);
#endif
}

int ConvolutionSparse1x1CPUKernel::DoConv1x1(int task_id) {
  int res_stride = matmul_param_->col_ - task_id * thread_stride_;
  int cur_oc = MSMIN(thread_stride_, res_stride);
  if (cur_oc <= 0) {
    return RET_OK;
  }
  auto bias = (bias_data_ == nullptr) ? nullptr : reinterpret_cast<float *>(bias_data_) + thread_stride_ * task_id;
  MatMulOpt(pack_input_, weight_ptr_ + task_id * thread_stride_ * matmul_param_->deep_,
            output_ptr_ + task_id * thread_stride_, bias, matmul_param_->act_type_, matmul_param_->deep_,
            matmul_param_->row_, cur_oc, matmul_param_->col_, OutType_Nhwc);
  return RET_OK;
}

int ConvolutionSparse1x1CPUKernel::DoConv1x1Hw(int task_id) {
  int res_stride = matmul_param_->row_ - task_id * thread_stride_;
  int cur_hw_ = MSMIN(thread_stride_, res_stride);
  if (cur_hw_ <= 0) {
    return RET_OK;
  }

  float *thread_input_ptr = input_ptr_ + task_id * thread_stride_ * matmul_param_->deep_;
  float *thread_pack_input = pack_input_ + task_id * row_tile_ * matmul_param_->deep_;
  float *thread_output_ptr = output_ptr_ + task_id * thread_stride_ * matmul_param_->col_;
  float *cur_intput = thread_input_ptr;
  float *cur_output = thread_output_ptr;
  for (int i = 0; i < cur_hw_; i += row_tile_) {
    int cur_rows = (cur_hw_ - i >= row_tile_) ? row_tile_ : (cur_hw_ - i);
    PackMatmulInput(cur_intput, thread_pack_input, cur_rows, matmul_param_->deep_);
    MatMulOpt(thread_pack_input, weight_ptr_, cur_output, reinterpret_cast<float *>(bias_data_),
              matmul_param_->act_type_, matmul_param_->deep_, cur_rows, matmul_param_->col_, matmul_param_->col_,
              OutType_Nhwc);
    cur_intput += row_tile_ * matmul_param_->deep_;
    cur_output += row_tile_ * matmul_param_->col_;
  }

  return RET_OK;
}

int ConvolutionSparse1x1CPUKernel::Run() {
  if (IsTrain() && is_trainable()) {
    PackWeight();
  }
  ConvSparseImplementation();
  return RET_OK;
}

void ConvolutionSparse1x1CPUKernel::PackWeight() {
  auto filter_tensor = in_tensors_.at(kWeightIndex);
  auto input_channel = filter_tensor->Channel();
  auto output_channel = filter_tensor->Batch();

  int size = input_channel * UP_ROUND(output_channel, col_tile_) * sizeof(float);
  int down_size = input_channel * DOWN_DIV(output_channel, col_tile_) * col_tile_ * sizeof(float);

  auto filter_weights = reinterpret_cast<float *>(filter_tensor->data_c());
  for (int i = 0; i < output_channel; ++i) {
    for (int j = 0; j < input_channel; ++j) {
      t_weight_ptr_[j * output_channel + i] = filter_weights[i * input_channel + j];
    }
  }

  memset(reinterpret_cast<char *>(weight_ptr_) + down_size, 0, size - down_size);
#ifdef ENABLE_AVX
  RowMajor2Col16Major(reinterpret_cast<float *>(filter_tensor->MutableData()), weight_ptr_, output_channel,
                      input_channel);
#elif defined(ENABLE_ARM32)
  RowMajor2Col4Major(reinterpret_cast<float *>(filter_tensor->MutableData()), weight_ptr_, output_channel,
                     input_channel);
#else
  RowMajor2Col8Major(reinterpret_cast<float *>(filter_tensor->MutableData()), weight_ptr_, output_channel,
                     input_channel);
#endif
}

int ConvolutionSparse1x1CPUKernel::Eval() {
  InnerKernel::Eval();
  if (is_trainable()) {
    PackWeight();
  }
  return RET_OK;
}

}  // namespace mindspore::kernel
