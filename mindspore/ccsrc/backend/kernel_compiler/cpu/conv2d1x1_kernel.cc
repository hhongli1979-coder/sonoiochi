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
#include "backend/kernel_compiler/cpu/conv2d1x1_kernel.h"
#include <algorithm>
#include "utils/ms_utils.h"
#include "common/thread_pool.h"
#include "backend/kernel_compiler/cpu/nnacl/fp32/matmul_fp32.h"
#include "backend/kernel_compiler/cpu/nnacl/base/conv1x1_base.h"

namespace mindspore {
namespace kernel {
Conv2D1X1Kernel::~Conv2D1X1Kernel() {
  if (weight_ptr_ != nullptr) {
    delete weight_ptr_;
    weight_ptr_ = nullptr;
  }
  if (input_ptr_ != nullptr) {
    delete input_ptr_;
    input_ptr_ = nullptr;
  }
  if (pack_input_ != nullptr) {
    delete pack_input_;
    pack_input_ = nullptr;
  }
}

void Conv2D1X1Kernel::InitKernel(const CNodePtr &kernel_node) {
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
  InitWeight();
  InitMatmulParam();
  InitConv2D1x1Param();
}

void Conv2D1X1Kernel::InitWeight() {
  int length = conv_param_->input_channel_ * UP_ROUND(conv_param_->output_channel_, col_tile_);
  int down_len = conv_param_->input_channel_  * DOWN_DIV(conv_param_->output_channel_, col_tile_) * col_tile_ ;
  weight_ptr_ = new (std::nothrow) float[length];
  if (weight_ptr_ == nullptr) {
    MS_LOG(EXCEPTION) << "Conv2D1x1 new weight_ptr_ error!";
  }
  size_t size = (length - down_len) * sizeof(float);
  if (memset_s(weight_ptr_ + down_len, size, 0, size) != EOK) {
    MS_LOG(EXCEPTION) << "Conv2D1x1 memset weight_ptr_ error!";
  }
}

void Conv2D1X1Kernel::InitMatmulParam() {
  matmul_param_.row_ = conv_param_->output_h_ * conv_param_->output_w_;
  matmul_param_.col_ = conv_param_->output_channel_;
  matmul_param_.deep_ = conv_param_->input_channel_;
  matmul_param_.row_align_ = UP_ROUND(matmul_param_.row_, row_tile_);
  matmul_param_.col_align_ = UP_ROUND(matmul_param_.col_, col_tile_);
  matmul_param_.act_type_ = conv_param_->act_type_;
}

void Conv2D1X1Kernel::InitConv2D1x1Param() {
  if ((matmul_param_.row_ > (row_tile_ * conv_param_->thread_num_)) && (matmul_param_.row_ > matmul_param_.col_)) {
    multi_thread_by_hw_ = true;
    thread_count_ = MSMIN(conv_param_->thread_num_, UP_DIV(matmul_param_.row_, row_tile_));
    if (thread_count_ <= 0) {
      MS_LOG(EXCEPTION) << "Conv2D1X1 thread_count_ must be greater than 0!";
    }
    thread_stride_ = UP_DIV(UP_DIV(matmul_param_.row_, row_tile_), thread_count_) * row_tile_;
  } else {
    multi_thread_by_hw_ = false;
    thread_count_ = MSMIN(conv_param_->thread_num_, UP_DIV(matmul_param_.col_, col_tile_));
    if (thread_count_ <= 0) {
      MS_LOG(EXCEPTION) << "Conv2D1X1 thread_count_ must be greater than 0!";
    }
    thread_stride_ = UP_DIV(UP_DIV(matmul_param_.col_, col_tile_), thread_count_) * col_tile_;
  }

  pre_trans_input_ = (conv_param_->pad_u_ != 0 || conv_param_->pad_l_ != 0 || conv_param_->stride_h_ != 1 ||
                      conv_param_->stride_w_ != 1);
  if (pre_trans_input_) {
    const size_t length = matmul_param_.row_ * matmul_param_.deep_;
    input_ptr_ = new (std::nothrow) float[length];
    if (input_ptr_ == nullptr) {
      MS_LOG(EXCEPTION) << "Conv2D1x1 new input_ptr_ error!";
    }
    if (memset_s(input_ptr_, length * sizeof(float), 0, length * sizeof(float )) != EOK) {
      MS_LOG(EXCEPTION) << "Conv2D1x1 memset input_ptr_ error!";
    }
  }

  int pack_input_size = multi_thread_by_hw_ ? thread_count_ * row_tile_ * matmul_param_.deep_
                                            : matmul_param_.row_align_ * matmul_param_.deep_;
  pack_input_ = new (std::nothrow) float[pack_input_size];
  if (pack_input_ == nullptr) {
    MS_LOG(EXCEPTION) << "Conv2D1x1 new pack_input_ error!";
  }
}

void Conv2D1X1Kernel::CopyWeightData(const float *weight) {
#ifdef ENABLE_AVX
  RowMajor2Col16Major(origin_weight_, weight_ptr_,  conv_param_->output_channel_, conv_param_->input_channel_);
#elif defined(ENABLE_ARM32)
  RowMajor2Col4Major(origin_weight_, weight_ptr_,  conv_param_->output_channel_, conv_param_->input_channel_);
#else
  RowMajor2Col8Major(weight, weight_ptr_, conv_param_->output_channel_, conv_param_->input_channel_);
#endif
}

void Conv2D1X1Kernel::PackMatmulInput(const float *src_ptr, float *dst_ptr, int row, int col) {
#ifdef ENABLE_AVX
  RowMajor2Col6Major(src_ptr, dst_ptr, row, col);
#elif defined(ENABLE_SSE)
  RowMajor2Col4Major(src_ptr, dst_ptr, row, col);
#else
  RowMajor2Col12Major(src_ptr, dst_ptr, row, col);
#endif
}

int Conv2D1X1Kernel::DoConv1x1Hw(int task_id) {
  int res_stride = matmul_param_.row_ - task_id * thread_stride_;
  int cur_hw_ = MSMIN(thread_stride_, res_stride);
  if (cur_hw_ <= 0) {
    return common::SUCCESS;
  }
  float *thread_input_ptr = input_ptr_ + task_id * thread_stride_ * matmul_param_.deep_;
  float *thread_pack_input = pack_input_ + task_id * row_tile_ * matmul_param_.deep_;
  float *thread_output_ptr = output_ptr_ + task_id * thread_stride_ * matmul_param_.col_;
  float *cur_intput = thread_input_ptr;
  float *cur_output = thread_output_ptr;
  for (int i = 0; i < cur_hw_; i += row_tile_) {
    int cur_rows = (cur_hw_ - i >= row_tile_) ? row_tile_ : (cur_hw_ - i);
    PackMatmulInput(cur_intput, thread_pack_input, cur_rows, matmul_param_.deep_);
    MatMulOpt(thread_pack_input, weight_ptr_, cur_output, nullptr,
              matmul_param_.act_type_, matmul_param_.deep_, cur_rows, matmul_param_.col_, matmul_param_.col_,
              OutType_Nhwc);
    cur_intput += row_tile_ * matmul_param_.deep_;
    cur_output += row_tile_ * matmul_param_.col_;
  }
  return common::SUCCESS;
}

int Conv2D1X1Kernel::DoConv1x1(int task_id) {
  int res_stride = matmul_param_.col_ - task_id * thread_stride_;
  int cur_oc = MSMIN(thread_stride_, res_stride);
  if (cur_oc <= 0) {
    return common::SUCCESS;
  }
  MatMulOpt(pack_input_, weight_ptr_ + task_id * thread_stride_ * matmul_param_.deep_,
            output_ptr_ + task_id * thread_stride_, nullptr, matmul_param_.act_type_, matmul_param_.deep_,
            matmul_param_.row_, cur_oc, matmul_param_.col_, OutType_Nhwc);
  return common::SUCCESS;
}

void Conv2D1X1Kernel::ParallelRun() {
  int thread_index = 0;
  std::vector<common::Task> tasks;
  std::function<int(Conv2D1X1Kernel *, int)> execute_func;
  if (multi_thread_by_hw_) {
    execute_func = &Conv2D1X1Kernel::DoConv1x1Hw;
  } else {
    PackMatmulInput(input_ptr_, pack_input_, matmul_param_.row_, matmul_param_.deep_);
    execute_func = &Conv2D1X1Kernel::DoConv1x1;
  }
  
  while (thread_index < thread_count_) {
    tasks.emplace_back(std::bind(execute_func, this, thread_index));
    thread_index++;
  }
  (void)common::ThreadPool::GetInstance().SyncRun(tasks);
}

bool Conv2D1X1Kernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                             const std::vector<kernel::AddressPtr> & /*workspace*/,
                             const std::vector<kernel::AddressPtr> &outputs) {
  auto *input = reinterpret_cast<float *>(inputs[0]->addr);
  auto *weight = reinterpret_cast<float *>(inputs[0]->addr);
  auto *output = reinterpret_cast<float *>(outputs[0]->addr);
  CopyWeightData(weight);
  for (int batch_index = 0; batch_index < conv_param_->input_batch_; batch_index++) {
    output_ptr_ = output + batch_index * matmul_param_.row_ * matmul_param_.col_;
    auto tmp_in = input + batch_index * conv_param_->input_h_ * conv_param_->input_w_ * conv_param_->input_channel_;
    if (pre_trans_input_) {
      Conv1x1InputPack(tmp_in, input_ptr_, conv_param_, sizeof(float));
    } else {
      input_ptr_ = tmp_in;
    }
    ParallelRun();
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
