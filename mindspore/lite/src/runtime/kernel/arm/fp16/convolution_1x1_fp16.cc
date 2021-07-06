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

#include "src/runtime/kernel/arm/fp16/convolution_1x1_fp16.h"
#include "nnacl/base/conv1x1_base.h"
#include "nnacl/fp16/cast_fp16.h"
#include "nnacl/fp16/pack_fp16.h"
#include "src/runtime/kernel/arm/fp16/layout_transform_fp16.h"
#include "include/errorcode.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_MEMORY_FAILED;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
int Convolution1x1FP16CPUKernel::InitMatmulParam() {
  matmul_param_->row_ = conv_param_->output_h_ * conv_param_->output_w_;
  matmul_param_->col_ = conv_param_->output_channel_;
  matmul_param_->deep_ = conv_param_->input_channel_;
  matmul_param_->row_align_ = UP_ROUND(matmul_param_->row_, row_tile_);
  matmul_param_->col_align_ = UP_ROUND(matmul_param_->col_, col_tile_);
  matmul_param_->act_type_ = conv_param_->act_type_;
  return RET_OK;
}

Convolution1x1FP16CPUKernel::~Convolution1x1FP16CPUKernel() {
  FreeTmpBuffer();
  if (weight_ptr_ != nullptr) {
    free(weight_ptr_);
    weight_ptr_ = nullptr;
  }
  if (matmul_param_ != nullptr) {
    delete matmul_param_;
    matmul_param_ = nullptr;
  }
  return;
}

int Convolution1x1FP16CPUKernel::InitConv1x1Param() {
  pre_trans_input_ = (conv_param_->pad_u_ != 0 || conv_param_->pad_l_ != 0 || conv_param_->stride_h_ != 1 ||
                      conv_param_->stride_w_ != 1);

  if ((matmul_param_->row_ > (row_tile_ * op_parameter_->thread_num_)) && (matmul_param_->row_ > matmul_param_->col_)) {
    multi_thread_by_hw_ = true;
    thread_count_ = MSMIN(op_parameter_->thread_num_, UP_DIV(matmul_param_->row_, row_tile_));
    if (thread_count_ <= 0) {
      MS_LOG(ERROR) << "thread_count_ must be greater than 0!";
      return RET_ERROR;
    }
    thread_stride_ = UP_DIV(UP_DIV(matmul_param_->row_, row_tile_), thread_count_) * row_tile_;
  } else {
    multi_thread_by_hw_ = false;
    thread_count_ = MSMIN(op_parameter_->thread_num_, UP_DIV(matmul_param_->col_, col_tile_));
    if (thread_count_ <= 0) {
      MS_LOG(ERROR) << "thread_count_ must be greater than 0!";
      return RET_ERROR;
    }
    thread_stride_ = UP_DIV(UP_DIV(matmul_param_->col_, col_tile_), thread_count_) * col_tile_;
  }

  if (pre_trans_input_) {
    input_ptr_ = reinterpret_cast<float16_t *>(malloc(matmul_param_->row_ * matmul_param_->deep_ * sizeof(float16_t)));
    if (input_ptr_ == nullptr) {
      MS_LOG(ERROR) << "Conv1x1 Malloc input_ptr_ error!";
      return RET_MEMORY_FAILED;
    }
    memset(input_ptr_, 0, matmul_param_->row_ * matmul_param_->deep_ * sizeof(float16_t));
  }
  return RET_OK;
}

int Convolution1x1FP16CPUKernel::InitWeightBias() {
  auto weight_tensor = in_tensors_.at(kWeightIndex);
  auto input_channel = weight_tensor->Channel();
  auto output_channel = weight_tensor->Batch();

  if (in_tensors_.size() == 3) {
    size_t size = UP_ROUND(output_channel, col_tile_) * sizeof(float16_t);
    size_t bias_size = output_channel * sizeof(float16_t);
    if (bias_data_ == nullptr) {
      bias_data_ = malloc(size);
      if (bias_data_ == nullptr) {
        MS_LOG(ERROR) << "Conv1x1 Malloc bias_ptr_ error!";
        return RET_ERROR;
      }
    }
    void *bias_origin_tmp = IsTrainable() ? in_tensors_.at(2)->data_c() : origin_bias_;
    memcpy(bias_data_, bias_origin_tmp, output_channel * sizeof(float16_t));
    memset(reinterpret_cast<char *>(bias_data_) + bias_size, 0, size - bias_size);
  }

  size_t size = input_channel * UP_ROUND(output_channel, col_tile_) * sizeof(float16_t);
  size_t down_size = input_channel * DOWN_DIV(output_channel, col_tile_) * col_tile_ * sizeof(float16_t);
  if (weight_ptr_ == nullptr) {
    weight_ptr_ = reinterpret_cast<float16_t *>(malloc(size));
    if (weight_ptr_ == nullptr) {
      MS_LOG(ERROR) << "Conv1x1 Malloc weight_ptr_ error!";
      return RET_ERROR;
    }
  }
  void *weight_origin_tmp = IsTrainable() ? weight_tensor->data_c() : origin_weight_;
  memset(reinterpret_cast<char *>(weight_ptr_) + down_size, 0, size - down_size);
#ifdef ENABLE_ARM64
  size_t r16div = UP_ROUND(output_channel, C16NUM) / C16NUM;
  size_t row16 = r16div * C16NUM;
  RowMajor2Col16MajorFp16Opt(static_cast<float16_t *>(weight_origin_tmp), weight_ptr_, row16, input_channel);
  if (output_channel != row16) {
    size_t stride = row16 * input_channel;
    RowMajor2Col8MajorFp16(static_cast<float16_t *>(weight_origin_tmp) + stride, weight_ptr_ + stride,
                           output_channel - row16, input_channel, false);
  }
#else
  ColMajor2Row8MajorFp16(weight_origin_tmp, weight_ptr_, input_channel, output_channel, true);
#endif
  return RET_OK;
}

int Convolution1x1FP16CPUKernel::Init() {
#ifdef ENABLE_ARM64
  row_tile_ = C12NUM;
  col_tile_ = C16NUM;
  oc_res_ = conv_param_->output_channel_ % C8NUM;
#else
  row_tile_ = C12NUM;
  col_tile_ = C8NUM;
#endif
  matmul_param_ = new (std::nothrow) MatMulParameter();
  if (matmul_param_ == nullptr) {
    MS_LOG(ERROR) << "Init matmul_param_ failed.";
    return RET_ERROR;
  }
  int ret = InitWeightBias();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init weight bias failed.";
    return ret;
  }
  return RET_OK;
}

void Convolution1x1FP16CPUKernel::FreeTmpBuffer() {
  if (pre_trans_input_ && input_ptr_ != nullptr) {
    free(input_ptr_);
    input_ptr_ = nullptr;
  }
  return;
}

int Convolution1x1FP16CPUKernel::ReSize() {
  FreeTmpBuffer();
  auto ret = ConvolutionBaseCPUKernel::Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "ConvolutionBase init failed.";
    return ret;
  }
  ret = InitMatmulParam();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init matmul param failed.";
    return ret;
  }
  ret = InitConv1x1Param();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init conv1x1 param failed.";
    return ret;
  }
  return RET_OK;
}

void Convolution1x1FP16CPUKernel::RowMajor2ColMajor(float16_t *origin_input, float16_t *input, int row, int col) {
#ifdef ENABLE_ARM64
  int remain_hw = row;
  int r12div = remain_hw / C12NUM;
  size_t input_stride = col * C12NUM;
  for (int i = 0; i < r12div; i++, origin_input += input_stride, input += input_stride) {
    RowMajor2Col12MajorFp16Opt(origin_input, input, C12NUM, col);
  }
  remain_hw -= r12div * C12NUM;
  if (remain_hw == 0) {
    return;
  }
  int r8div = remain_hw / C8NUM;
  input_stride = col * C8NUM;
  for (int i = 0; i < r8div; i++, origin_input += input_stride, input += input_stride) {
    RowMajor2Col8MajorFp16(origin_input, input, C8NUM, col, false);
  }
  remain_hw -= r8div * C8NUM;
  if (remain_hw == 0) {
    return;
  }
  int r4div = remain_hw / C4NUM;
  input_stride = col * C4NUM;
  for (int i = 0; i < r4div; i++, origin_input += input_stride, input += input_stride) {
    RowMajor2Col4MajorFp16(origin_input, input, C4NUM, col, false);
  }
  remain_hw -= r4div * C4NUM;
  if (remain_hw == 0) {
    return;
  }
  input_stride = col;
  for (int i = 0; i < remain_hw; i++, origin_input += input_stride, input += input_stride) {
    RowMajor2ColMajorFp16(origin_input, input, C1NUM, col, false);
  }
#else
  RowMajor2Col12MajorFp16Opt(origin_input, input, row, col);
#endif
}

int Convolution1x1FP16CPUKernel::RunMatMul(float16_t *input, float16_t *weight_ptr, float16_t *output, float16_t *bias,
                                           int row, int col) {
#ifdef ENABLE_ARM64
  int output_col = UP_ROUND(matmul_param_->col_, C8NUM);
  int remain_hw = row;
  int r12div = remain_hw / C12NUM;
  size_t input_stride = matmul_param_->deep_ * C12NUM;
  size_t output_stride = C12NUM * output_col;
  for (int i = 0; i < r12div; i++, input += input_stride, output += output_stride) {
    MatMulRow12Fp16Opt(input, weight_ptr, output, bias, matmul_param_->act_type_, matmul_param_->deep_, C12NUM, col,
                       output_col, OutType_Nhwc);
  }
  remain_hw -= r12div * C12NUM;
  if (remain_hw == 0) {
    return RET_OK;
  }
  int r8div = remain_hw / C8NUM;
  input_stride = matmul_param_->deep_ * C8NUM;
  output_stride = C8NUM * output_col;
  for (int i = 0; i < r8div; i++, input += input_stride, output += output_stride) {
    MatMulRow8Fp16Opt(input, weight_ptr, output, bias, matmul_param_->act_type_, matmul_param_->deep_, C8NUM, col,
                      output_col, OutType_Nhwc);
  }
  remain_hw -= r8div * C8NUM;
  if (remain_hw == 0) {
    return RET_OK;
  }
  int r4div = remain_hw / C4NUM;
  input_stride = matmul_param_->deep_ * C4NUM;
  output_stride = C4NUM * output_col;
  for (int i = 0; i < r4div; i++, input += input_stride, output += output_stride) {
    MatMulRow4Fp16Opt(input, weight_ptr, output, bias, matmul_param_->act_type_, matmul_param_->deep_, C4NUM, col,
                      output_col, OutType_Nhwc);
  }
  remain_hw -= r4div * C4NUM;
  if (remain_hw == 0) {
    return RET_OK;
  }
  input_stride = matmul_param_->deep_;
  output_stride = output_col;
  for (int i = 0; i < remain_hw; i++, input += input_stride, output += output_stride) {
    MatMulRow1Fp16Opt(input, weight_ptr, output, bias, matmul_param_->act_type_, matmul_param_->deep_, 1, col,
                      output_col, OutType_Nhwc);
  }
#else
  MatMul12x8A32Fp16(input, weight_ptr, output, bias, matmul_param_->act_type_, matmul_param_->deep_, row, col,
                    matmul_param_->col_, OutType_Nhwc);
#endif
  return RET_OK;
}

int Convolution1x1FP16CPUKernel::RunOc(int task_id) {
  int cur_stride = matmul_param_->col_ - task_id * thread_stride_;
  int cur_oc = MSMIN(thread_stride_, cur_stride);
  if (cur_oc <= 0) {
    return RET_OK;
  }

  float16_t *weight = weight_ptr_ + task_id * thread_stride_ * matmul_param_->deep_;
  float16_t *output = output_ptr_ + task_id * thread_stride_;
  float16_t *bias =
    (bias_data_ == nullptr) ? nullptr : reinterpret_cast<float16_t *>(bias_data_) + thread_stride_ * task_id;

  return RunMatMul(pack_input_, weight, output, bias, matmul_param_->row_, cur_oc);
}

int Convolution1x1FP16CPUKernel::RunHw(int task_id) {
  int res_stride = matmul_param_->row_ - task_id * thread_stride_;
  int cur_hw = MSMIN(thread_stride_, res_stride);
  if (cur_hw <= 0) {
    return RET_OK;
  }

  float16_t *origin_input = input_ptr_ + task_id * thread_stride_ * matmul_param_->deep_;
  float16_t *input = pack_input_ + task_id * thread_stride_ * matmul_param_->deep_;
  float16_t *output = output_ptr_ + task_id * thread_stride_ * matmul_param_->col_;

  RowMajor2ColMajor(origin_input, input, cur_hw, matmul_param_->deep_);
  return RunMatMul(input, weight_ptr_, output, reinterpret_cast<float16_t *>(bias_data_), cur_hw, matmul_param_->col_);
}

static int Convolution1x1Fp16RunOc(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  auto conv = reinterpret_cast<Convolution1x1FP16CPUKernel *>(cdata);
  auto error_code = conv->RunOc(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Convolution1x1 Fp16 Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

static int Convolution1x1Fp16RunHw(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  auto conv = reinterpret_cast<Convolution1x1FP16CPUKernel *>(cdata);
  auto error_code = conv->RunHw(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Convolution1x1 Fp16 Run hw error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int Convolution1x1FP16CPUKernel::Run() {
  float16_t *input_data = reinterpret_cast<float16_t *>(in_tensors_.at(0)->data_c());
  float16_t *output_data = reinterpret_cast<float16_t *>(out_tensors_.at(0)->data_c());
  MS_ASSERT(input_data != nullptr);
  MS_ASSERT(output_data != nullptr);
  pack_input_ = reinterpret_cast<float16_t *>(
    ctx_->allocator->Malloc(matmul_param_->row_align_ * matmul_param_->deep_ * sizeof(float16_t)));
  if (pack_input_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc pack_input_ error!";
    return RET_MEMORY_FAILED;
  }
  if (IsTrainable() && (IsTrain() || IsRepack())) {
    auto ret = InitWeightBias();
    if (ret != 0) {
      MS_LOG(ERROR) << "Convolution 1x1 fp16 repack weight failure";
      return RET_ERROR;
    }
    is_repack_ = false;
  }

  for (int batch_index = 0; batch_index < conv_param_->input_batch_; batch_index++) {
    float16_t *cur_batch_output = output_data + batch_index * matmul_param_->row_ * matmul_param_->col_;
#ifdef ENABLE_ARM64
    if (oc_res_ == 0) {  // not need to malloc dst
      output_ptr_ = cur_batch_output;
    } else {  // need to malloc dst to align block
      if (output_ptr_ == nullptr) {
        int oc_block_num = UP_DIV(conv_param_->output_channel_, C8NUM);
        output_ptr_ = reinterpret_cast<float16_t *>(
          ctx_->allocator->Malloc(matmul_param_->row_ * oc_block_num * C8NUM * sizeof(float16_t)));
        if (output_ptr_ == nullptr) {
          ctx_->allocator->Free(pack_input_);
          pack_input_ = nullptr;
          MS_LOG(ERROR) << "malloc tmp output data failed.";
          return RET_ERROR;
        }
      }
    }
#else
    output_ptr_ = cur_batch_output;
#endif

    float16_t *batch_in =
      input_data + batch_index * conv_param_->input_h_ * conv_param_->input_w_ * conv_param_->input_channel_;
    if (pre_trans_input_) {
      Conv1x1InputPack(batch_in, input_ptr_, conv_param_, sizeof(float16_t));
    } else {
      input_ptr_ = batch_in;
    }

    int ret = RET_ERROR;
    if (multi_thread_by_hw_) {
      ret = ParallelLaunch(this->context_, Convolution1x1Fp16RunHw, this, thread_count_);
    } else {
      RowMajor2ColMajor(input_ptr_, pack_input_, matmul_param_->row_, matmul_param_->deep_);
      ret = ParallelLaunch(this->context_, Convolution1x1Fp16RunOc, this, thread_count_);
    }
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "ParallelLaunch failed.";
      ctx_->allocator->Free(pack_input_);
      pack_input_ = nullptr;
#ifdef ENABLE_ARM64
      if (oc_res_ != 0) {
        ctx_->allocator->Free(output_ptr_);
        output_ptr_ = nullptr;
      }
#endif
      return ret;
    }
#ifdef ENABLE_ARM64
    if (oc_res_ != 0) {
      PackNHWC8ToNHWCFp16(output_ptr_, cur_batch_output, 1, matmul_param_->row_, matmul_param_->col_);
    }
#endif
  }
  ctx_->allocator->Free(pack_input_);
  pack_input_ = nullptr;
#ifdef ENABLE_ARM64
  if (oc_res_ != 0) {
    ctx_->allocator->Free(output_ptr_);
    output_ptr_ = nullptr;
  }
#endif
  return RET_OK;
}

int Convolution1x1FP16CPUKernel::Eval() {
  if (IsTrainable()) {
    is_repack_ = true;
  }
  return InnerKernel::Eval();
}

}  // namespace mindspore::kernel
