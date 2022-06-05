/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "src/runtime/kernel/cpu/gather_kernel.h"
#include <algorithm>
#include "src/runtime/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Gather;

namespace mindspore::kernel {
int GatherCPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), kInputSize2);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);
  CHECK_NULL_RETURN(in_tensors_.at(THIRD_INPUT));
  CHECK_NULL_RETURN(in_tensors_.at(THIRD_INPUT)->data());
  return CPUKernel::Prepare();
}

int GatherCPUKernel::ReSize() {
  auto ret = CPUKernel::ReSize();
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Gather resize failed.";
  }
  return ChooseThreadCuttingStrategy();
}

int GatherCPUKernel::Run() { return CPUKernel::Run(); }

int GatherCPUKernel::UpdateThreadNumProcess(int32_t kernel_type, int64_t per_unit_load_num, int64_t per_unit_store_num,
                                            int64_t unit_num) {
  auto all_bytes = static_cast<int64_t>(out_tensors_.front()->Size());
  constexpr int kMinCostPerThread = 16384;
  if (all_bytes <= static_cast<int64_t>(kMinCostPerThread)) {
    thread_num_ = 1;
    return RET_OK;
  }

  thread_num_ =
    lite::UpdateThreadNum(kernel_type, per_unit_load_num, per_unit_store_num, unit_num, op_parameter_->thread_num_);
  return lite::RET_OK;
}

int GatherCPUKernel::ChooseThreadCuttingStrategy() {
  auto gather_param = reinterpret_cast<GatherParameter *>(op_parameter_);
  auto in_shape = in_tensors_[FIRST_INPUT]->shape();
  int64_t outer_size = 1;
  for (int i = 0; i < gather_param->axis_; ++i) {
    outer_size *= in_shape[i];
  }
  auto index_num = in_tensors_[SECOND_INPUT]->ElementsNum();
  block_boundary_infos_.clear();
  if (outer_size == 0 || index_num == 0 || gather_param->byte_inner_ == 0) {
    gather_param->block_num_ = 0;
    return RET_OK;
  }
  int64_t block_size = 1;
  auto total_block = outer_size * index_num;
  if (UpdateThreadNumPass(TC_PTYPE(PrimitiveType_Gather), 0, gather_param->byte_inner_,
                          out_tensors_[FIRST_INPUT]->Size()) != RET_OK) {
    return RET_ERROR;
  }
  block_size = total_block / thread_num_;
  auto remain_block = total_block - block_size * thread_num_;
  int64_t start = 0;
  while (start < total_block) {
    GatherBlockBoundary block_boundary_info{};
    block_boundary_info.begin_batch_ = start / index_num;
    block_boundary_info.begin_index_ = start % index_num;
    start += block_size;
    if (remain_block > 0) {
      ++start;
      --remain_block;
    }
    if (start >= total_block) {
      start = total_block;
    }
    block_boundary_info.end_batch_ = start / index_num;
    block_boundary_info.end_index_ = start % index_num;
    block_boundary_infos_.push_back(block_boundary_info);
  }
  gather_param->gather_block_boundary_ = block_boundary_infos_.data();
  gather_param->block_num_ = block_boundary_infos_.size();
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Gather, CPUKernelCreator<GatherCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_Gather, CPUKernelCreator<GatherCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_Gather, CPUKernelCreator<GatherCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeBool, PrimitiveType_Gather, CPUKernelCreator<GatherCPUKernel>)
}  // namespace mindspore::kernel
