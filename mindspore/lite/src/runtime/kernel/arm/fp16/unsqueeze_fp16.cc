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

#include "src/runtime/kernel/arm/fp16/unsqueeze_fp16.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Unsqueeze;

namespace mindspore::kernel {
int UnsqueezeFp16CPUKernel::DoUnsqueeze(int task_id) {
  size_t size = MSMIN(thread_sz_stride_, data_size_ - task_id * thread_sz_stride_);
  if (size == 0) {
    return RET_OK;
  }
  size_t offset = task_id * thread_sz_stride_ * sizeof(float16_t);
  MS_ASSERT(in_ptr_);
  MS_ASSERT(out_ptr_);
  int ret = Unsqueeze(in_ptr_ + offset, out_ptr_ + offset, size * sizeof(float16_t));
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "UnsqueezeRun error task_id[" << task_id << "] error_code[" << ret << "]";
    return ret;
  }
  return RET_OK;
}

int UnsqueezeFp16Run(void *cdata, int task_id) {
  auto g_kernel = reinterpret_cast<UnsqueezeFp16CPUKernel *>(cdata);
  auto ret = g_kernel->DoUnsqueeze(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "UnsqueezeRun error task_id[" << task_id << "] error_code[" << ret << "]";
    return ret;
  }
  return RET_OK;
}

int UnsqueezeFp16CPUKernel::Run() {
  tmp_in_ptr_ = ConvertInputFp32toFp16(in_tensors_.at(0), context_);
  if (tmp_in_ptr_ == nullptr) {
    MS_LOG(ERROR) << "Unsqueeze Fp16 input is nullptr";
    return RET_ERROR;
  }
  in_ptr_ = reinterpret_cast<int8_t *>(tmp_in_ptr_);
  out_ptr_ = reinterpret_cast<int8_t *>(out_tensors_.at(0)->MutableData());
  auto ret = ParallelLaunch(this->context_->thread_pool_, UnsqueezeFp16Run, this, thread_sz_count_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "UnsqueezeRun error error_code[" << ret << "]";
    return ret;
  }
  FreeTmpBuffer();
  return RET_OK;
}

void UnsqueezeFp16CPUKernel::FreeTmpBuffer() {
  if (in_tensors_.at(kInputIndex)->data_type() == kNumberTypeFloat32) {
    context_->allocator->Free(tmp_in_ptr_);
    tmp_in_ptr_ = nullptr;
  }
}

REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_Unsqueeze, LiteKernelCreator<UnsqueezeFp16CPUKernel>)
}  // namespace mindspore::kernel
