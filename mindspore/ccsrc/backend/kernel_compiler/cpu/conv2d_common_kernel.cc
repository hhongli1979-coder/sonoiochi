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
#include "backend/kernel_compiler/cpu/conv2d_common_kernel.h"
#include <algorithm>
#include "utils/ms_utils.h"
#include "common/thread_pool.h"
#include "backend/kernel_compiler/cpu/nnacl/fp32/matmul_fp32.h"
#include "backend/kernel_compiler/cpu/nnacl/fp32/conv_common_fp32.h"

namespace mindspore {
namespace kernel {
Conv2DCommonKernel::~Conv2DCommonKernel() {
  if (packed_weight_ != nullptr) {
    delete packed_weight_;
    packed_weight_ = nullptr;
  }
  if (packed_input_ != nullptr) {
    delete packed_input_;
    packed_input_ = nullptr;
  }
  if (col_major_input_!= nullptr) {
    delete col_major_input_;
    col_major_input_ = nullptr;
  }
}

void Conv2DCommonKernel::InitKernel(const CNodePtr &kernel_node) {
#ifdef ENABLE_AVX
  oc_black_ = C16NUM;
#elif defined(ENABLE_ARM32)
  oc_black_ = C4NUM;
#else
  oc_black_ = C8NUM;
#endif
  InitTempData();
}

void Conv2DCommonKernel::InitTempData() {
  int kernel_plane = conv_param_->kernel_h_ * conv_param_->kernel_w_;
  int oc_block_num = UP_ROUND(conv_param_->output_channel_, oc_black_);
  int pack_weight_size = oc_block_num * conv_param_->input_channel_ * kernel_plane;

  packed_weight_ = new (std::nothrow) float[pack_weight_size];
  if (packed_weight_ == nullptr) {
    MS_LOG(EXCEPTION) << "Conv2d new packed weight failed.";
  }
  memset_s(packed_weight_, pack_weight_size * sizeof(float), 0, pack_weight_size * sizeof(float));

#ifdef ENABLE_AVX
  int unit_size = conv_param_->kernel_h_ * conv_param_->kernel_w_ * conv_param_->input_channel_ * C6NUM * thread_count_;
#elif defined(ENABLE_SSE)
  int unit_size = conv_param_->kernel_h_ * conv_param_->kernel_w_ * conv_param_->input_channel_ * C4NUM * thread_count_;
#else
  int unit_size =
    conv_param_->kernel_h_ * conv_param_->kernel_w_ * conv_param_->input_channel_ * C12NUM * thread_count_;
#endif
  packed_input_ = new (std::nothrow) float[unit_size];
  if (packed_input_ == nullptr) {
    MS_LOG(EXCEPTION) << "Conv2D new packed input failed.";
  }

  col_major_input_ = new (std::nothrow) float[unit_size];
  if (col_major_input_ == nullptr) {
    MS_LOG(EXCEPTION) << "Conv2D new col_major_input_ failed.";
  }
}

void Conv2DCommonKernel::CopyWeightData(const float *weight) {
#ifdef ENABLE_AVX
  RowMajor2Col16Major(weight, packed_weight_,  conv_param_->output_channel_, conv_param_->input_channel_);
#elif defined(ENABLE_ARM32)
  RowMajor2Col4Major(weight, packed_weight_,  conv_param_->output_channel_, conv_param_->input_channel_);
#else
  RowMajor2Col8Major(weight, packed_weight_,  conv_param_->output_channel_, conv_param_->input_channel_);
#endif
}

int Conv2DCommonKernel::RunImpl(const float *input, float *output, int task_id) {
  ConvFp32(input, packed_input_, packed_weight_, nullptr, col_major_input_,
           output, task_id, conv_param_);
  return common::SUCCESS;
}

void Conv2DCommonKernel::ParallelRun(const float *input, float *output) {
  int thread_index = 0;
  std::vector<common::Task> tasks;
  std::function<int(Conv2DCommonKernel *, int)> execute_func;

  while (thread_index < thread_count_) {
    tasks.emplace_back(std::bind(&Conv2DCommonKernel::RunImpl, this, input, output, thread_index));
    thread_index++;
  }
  (void)common::ThreadPool::GetInstance().SyncRun(tasks);
}

bool Conv2DCommonKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                             const std::vector<kernel::AddressPtr> & /*workspace*/,
                             const std::vector<kernel::AddressPtr> &outputs) {
  const auto *input = reinterpret_cast<float *>(inputs[0]->addr);
  const auto *weight = reinterpret_cast<float *>(inputs[1]->addr);
  auto *output = reinterpret_cast<float *>(outputs[0]->addr);
  CopyWeightData(weight);
  ParallelRun(input, output);
  return true;
}
}  // namespace kernel
}  // namespace mindspore
