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

#include "src/runtime/kernel/arm/fp32_grad/elu_grad_fp32.h"
#include "include/errorcode.h"
#include "src/kernel_registry.h"
#include "src/runtime/runtime_api.h"
#include "nnacl/fp32_grad/activation_grad.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_EluGrad;

namespace mindspore::kernel {
int EluGradCPUKernel::Init() {
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int EluGradCPUKernel::ReSize() {
  return RET_OK;
}

int EluGradCPUKernel::DoExcute(int task_id) {
  auto yt_addr = reinterpret_cast<float *>(in_tensors_.at(0)->MutableData());
  auto input_addr = reinterpret_cast<float *>(in_tensors_.at(1)->MutableData());
  auto output_addr = reinterpret_cast<float *>(out_tensors_.at(0)->MutableData());
  size_t length = in_tensors_.at(0)->ElementsNum();

  int stride = UP_DIV(length, context_->thread_num_);
  int count = MSMIN(stride, length - stride * task_id);
  size_t start = stride * task_id;

  EluGrad(yt_addr + start, input_addr + start, count, output_addr + start, alpha_);
  return RET_OK;
}

int EluGradRun(void *cdata, int task_id) {
  auto elu_obj = reinterpret_cast<EluGradCPUKernel *>(cdata);
  auto ret = elu_obj->DoExcute(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "EluRun error task_id[" << task_id << "] error_code[" << ret << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int EluGradCPUKernel::Run() {
  auto ret = ParallelLaunch(this->context_->thread_pool_, EluGradRun, this, context_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Elu error: error_code[" << ret << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_EluGrad, LiteKernelCreator<EluGradCPUKernel>);
}  // namespace mindspore::kernel
