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

  size_t size = UP_ROUND(output_channel, col_tile_) * sizeof(float16_t);
  bias_data_ = malloc(size);
  if (bias_data_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc bias_ptr_ error!";
    return RET_ERROR;
  }
  memset(reinterpret_cast<char *>(bias_data_), 0, size);
  if (in_tensors_.size() == 3) {
    size_t bias_size = output_channel * sizeof(float16_t);
    void *bias_origin_tmp = IsTrainable() ? in_tensors_.at(2)->data_c() : origin_bias_;
    memcpy(bias_data_, bias_origin_tmp, bias_size);
  }
  size_t weight_size = input_channel * UP_ROUND(output_channel, col_tile_) * sizeof(float16_t);
  size_t down_size = input_channel * DOWN_DIV(output_channel, col_tile_) * col_tile_ * sizeof(float16_t);
  weight_ptr_ = reinterpret_cast<float16_t *>(malloc(weight_size));
  if (weight_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc weight_ptr_ error!";
    return RET_ERROR;
  }
  void *weight_origin_tmp = IsTrainable() ? weight_tensor->data_c() : origin_weight_;
  memset(reinterpret_cast<char *>(weight_ptr_) + down_size, 0, weight_size - down_size);
#ifdef ENABLE_ARM64
  size_t up_out = UP_ROUND(output_channel, col_tile_);
  size_t row16 = DOWN_ROUND(up_out, C16NUM);
  RowMajor2Col16MajorFp16Opt(static_cast<float16_t *>(weight_origin_tmp), weight_ptr_, MSMIN(row16, output_channel),
                             input_channel);
  if (output_channel > row16) {
    size_t stride = row16 * input_channel;
    RowMajor2Col8MajorFp16(static_cast<float16_t *>(weight_origin_tmp) + row16, weight_ptr_ + stride,
                           output_channel - row16, input_channel, false);
  }
#else
  ColMajor2Row8MajorFp16(weight_origin_tmp, weight_ptr_, input_channel, output_channel, true);
#endif
  return RET_OK;
}

int Convolution1x1FP16CPUKernel::Init() {
  col_tile_ = C8NUM;
#ifdef ENABLE_ARM64
  row_tile_ = 1;
  oc_res_ = conv_param_->output_channel_ % col_tile_;
#else
  row_tile_ = C12NUM;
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

void Convolution1x1FP16CPUKernel::RowMajor2ColMajor(float16_t *origin_input, float16_t *output, int row, int col) {
#ifdef ENABLE_ARM64
  RowMajor2ColMajorFun kernel[4] = {nullptr, Transpose4x8ARM64Fp16, Transpose8x8ARM64Fp16, Transpose12x8ARM64Fp16};
  int row_block = 0;
  size_t in_stride = col * sizeof(float16_t);
  int col8 = DOWN_ROUND(col, C8NUM);
  int row4 = DOWN_ROUND(row, C4NUM);
  for (int i = 0; i < row4; i += row_block, origin_input += row_block * col, output += row_block * col) {
    row_block = MSMIN(C12NUM, row4 - i);
    int ci = 0;
    for (; ci < col8; ci += C8NUM) {
      const float16_t *src_c = origin_input + ci;
      float16_t *dst_c = output + ci * row_block;
      kernel[row_block >> 2](src_c, dst_c, in_stride, row_block * sizeof(float16_t));
    }
    for (; ci < col; ci++) {
      const float16_t *src_c = origin_input + ci;
      float16_t *dst_c = output + ci * row_block;
      for (size_t i = 0; i < row_block; i++) {
        dst_c[i] = src_c[i * col];
      }
    }
  }
  if (row4 != row) {
    memcpy(output, origin_input, (row - row4) * col * sizeof(float16_t));
  }
#else
  RowMajor2Col12MajorFp16Opt(origin_input, output, row, col);
#endif
}

int Convolution1x1FP16CPUKernel::RunMatMul(float16_t *input, float16_t *weight_ptr, float16_t *output, float16_t *bias,
                                           int row, int col) {
#ifdef ENABLE_ARM64
  int output_col = UP_ROUND(matmul_param_->col_, C8NUM);
  int row4 = DOWN_ROUND(row, C4NUM);
  int row_block = 0;
  MatMulRowxColFun kernel[4] = {MatMulRow1xColFp16, MatMulRow4xColFp16, MatMulRow8xColFp16, MatMulRow12xColFp16};
  for (int i = 0; i < row4;
       i += row_block, input += matmul_param_->deep_ * row_block, output += output_col * row_block) {
    row_block = MSMIN(C12NUM, row4 - i);
    kernel[row_block >> 2](input, weight_ptr, output, bias, matmul_param_->act_type_, matmul_param_->deep_, row_block,
                           col, output_col);
  }
  for (; row4 < row; row4 += 1, input += matmul_param_->deep_, output += output_col) {
    kernel[0](input, weight_ptr, output, bias, matmul_param_->act_type_, matmul_param_->deep_, row_block, col,
              output_col);
  }
#else
  MatMul12x8A32Fp16(input, weight_ptr, output, bias, matmul_param_->act_type_, matmul_param_->deep_, row, col,
                    matmul_param_->col_, OutType_Nhwc);
#endif
  return RET_OK;
}  // namespace mindspore::kernel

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

void Convolution1x1FP16CPUKernel::FreeRunBuffer() {
  if (pack_input_ != nullptr) {
    ctx_->allocator->Free(pack_input_);
    pack_input_ = nullptr;
  }
#ifdef ENABLE_ARM64
  if (oc_res_ != 0 && output_ptr_ != nullptr) {
    ctx_->allocator->Free(output_ptr_);
    output_ptr_ = nullptr;
  }
#endif
}

int Convolution1x1FP16CPUKernel::Run() {
  float16_t *input_data = reinterpret_cast<float16_t *>(in_tensors_.at(0)->data_c());
  float16_t *output_data = reinterpret_cast<float16_t *>(out_tensors_.at(0)->data_c());
  MS_ASSERT(input_data != nullptr);
  MS_ASSERT(output_data != nullptr);
  if (input_data == nullptr || output_data == nullptr) {
    MS_LOG(ERROR) << "Convolution1x1 Fp16 get null tensor data!";
    return RET_ERROR;
  }
  pack_input_ = reinterpret_cast<float16_t *>(
    ctx_->allocator->Malloc(matmul_param_->row_align_ * matmul_param_->deep_ * sizeof(float16_t)));
  if (pack_input_ == nullptr) {
    MS_LOG(ERROR) << "Conv1x1 Malloc pack_input_ error!";
    return RET_MEMORY_FAILED;
  }
  if (IsTrainable() && (IsTrain() || IsRepack())) {
    auto ret = InitWeightBias();
    if (ret != 0) {
      FreeRunBuffer();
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
      FreeRunBuffer();
      return ret;
    }
#ifdef ENABLE_ARM64
    if (oc_res_ != 0) {
      PackNHWC8ToNHWCFp16(output_ptr_, cur_batch_output, 1, matmul_param_->row_, matmul_param_->col_);
      ctx_->allocator->Free(output_ptr_);
    }
#endif
  }
  FreeRunBuffer();
  return RET_OK;
}

int Convolution1x1FP16CPUKernel::Eval() {
  if (IsTrainable()) {
    is_repack_ = true;
  }
  return InnerKernel::Eval();
}

}  // namespace mindspore::kernel
