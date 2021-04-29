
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

#include "src/runtime/kernel/arm/fp16_grad/assign_fp16.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Assign;

namespace mindspore::kernel {

int AssignCPUKernelFp16::ReSize() { return RET_OK; }

int AssignCPUKernelFp16::Execute(int task_id) {
  auto x = reinterpret_cast<float16_t *>(in_tensors_.at(0)->data_c());
  auto y = reinterpret_cast<float16_t *>(in_tensors_.at(1)->data_c());
  int length = in_tensors_.at(0)->ElementsNum();

  int stride = UP_DIV(length, thread_count_);
  int count = MSMIN(stride, length - stride * task_id);

  int start = stride * task_id;

  if (count > 0) {
    memcpy(&(x[start]), &(y[start]), count * sizeof(float16_t));
  }
  return RET_OK;
}

int AssignFp16Run(void *cdata, int task_id) {
  MS_ASSERT(cdata != nullptr);
  auto Assign_kernel = reinterpret_cast<AssignCPUKernelFp16 *>(cdata);
  auto error_code = Assign_kernel->Execute(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "assign run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int AssignCPUKernelFp16::Run() {
  int error_code = ParallelLaunch(static_cast<const lite::InnerContext *>(this->context_)->thread_pool_, AssignFp16Run, this, thread_count_);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Assign function error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int AssignCPUKernelFp16::Init() { return RET_OK; }

REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_Assign, LiteKernelCreator<AssignCPUKernelFp16>)
}  // namespace mindspore::kernel
