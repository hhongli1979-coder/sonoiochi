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

#include "src/runtime/kernel/arm/fp16_grad/smooth_l1_loss_fp16_grad.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SmoothL1LossGrad;

namespace mindspore::kernel {

int SmoothL1LossGradCPUKernelFp16::ReSize() { return RET_OK; }

int SmoothL1LossGradCPUKernelFp16::Execute(int task_id) {
  SmoothL1LossParameter *smooth_l1_loss_param = reinterpret_cast<SmoothL1LossParameter *>(op_parameter_);

  auto predict = reinterpret_cast<float16_t *>(in_tensors_.at(0)->data_c());
  auto target = reinterpret_cast<float16_t *>(in_tensors_.at(1)->data_c());
  auto d_loss = reinterpret_cast<float16_t *>(in_tensors_.at(2)->data_c());
  auto *out = reinterpret_cast<float16_t *>(out_tensors_.at(0)->data_c());

  int length = in_tensors_.at(0)->ElementsNum();

  int stride = UP_DIV(length, thread_count_);
  int count = MSMIN(stride, length - stride * task_id);
  count = (count < 0) ? 0 : count;
  int start = stride * task_id;
  int end = start + count;

  const float16_t beta = (float16_t)smooth_l1_loss_param->beta_;

  for (int i = start; i < end; ++i) {
    float16_t diff = predict[i] - target[i];
    if (diff > beta) {
      out[i] = d_loss[i];
    } else if (diff < -beta) {
      out[i] = -d_loss[i];
    } else {
      out[i] = (diff / beta) * d_loss[i];
    }
  }
  return RET_OK;
}

int SmoothL1LossFp16GradRun(void *cdata, int task_id) {
  auto smooth_l1_loss_kernel = reinterpret_cast<SmoothL1LossGradCPUKernelFp16 *>(cdata);
  auto error_code = smooth_l1_loss_kernel->Execute(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SmoothL1LossGrad error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int SmoothL1LossGradCPUKernelFp16::Run() {
  int error_code = ParallelLaunch(static_cast<const lite::InnerContext *>(this->context_)->thread_pool_, SmoothL1LossFp16GradRun, this, thread_count_);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SmoothL1LossGrad function error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int SmoothL1LossGradCPUKernelFp16::Init() { return RET_OK; }


REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_SmoothL1LossGrad, LiteKernelCreator<SmoothL1LossGradCPUKernelFp16>)
}  // namespace mindspore::kernel
