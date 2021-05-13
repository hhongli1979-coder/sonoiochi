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

#include "src/runtime/kernel/arm/fp16_grad/sigmoid_cross_entropy_with_logits_fp16.h"
#include <math.h>
#include "src/kernel_registry.h"
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SigmoidCrossEntropyWithLogits;

namespace mindspore::kernel {

int SigmoidCrossEntropyWithLogitsCPUKernelFp16::ReSize() { return RET_OK; }

int SigmoidCrossEntropyWithLogitsCPUKernelFp16::Execute(int task_id) {
  auto logits = reinterpret_cast<float16_t *>(in_tensors_.at(0)->data_c());
  auto labels = reinterpret_cast<float16_t *>(in_tensors_.at(1)->data_c());
  auto *out = reinterpret_cast<float16_t *>(out_tensors_.at(0)->data_c());
  const size_t tensor_len = in_tensors_.at(0)->ElementsNum();

  const float16_t zero = 0.0f;
  const float16_t one = 1.0f;
  const float16_t two = 2.0f;

  for (uint64_t i = 0; i < tensor_len; ++i) {
    if (logits[i] >= zero) {
      out[i] = log1pf(exp(logits[i] - two * logits[i])) - logits[i] * (labels[i] - one);
    } else {
      out[i] = log1pf(exp(logits[i])) - logits[i] * labels[i];
    }
  }

  return RET_OK;
}

int SigmoidCrossEntropyWithLogitsFp16Run(void *cdata, int task_id) {
  auto sig_crs_ent_kernel = reinterpret_cast<SigmoidCrossEntropyWithLogitsCPUKernelFp16 *>(cdata);
  auto error_code = sig_crs_ent_kernel->Execute(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int SigmoidCrossEntropyWithLogitsCPUKernelFp16::Run() {
  int error_code = ParallelLaunch(static_cast<const lite::InnerContext *>(this->context_)->thread_pool_, SigmoidCrossEntropyWithLogitsFp16Run, this, 1);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SigmoidCrossEntropyWithLogits function error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int SigmoidCrossEntropyWithLogitsCPUKernelFp16::Init() { return RET_OK; }


REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_SigmoidCrossEntropyWithLogits,
           LiteKernelCreator<SigmoidCrossEntropyWithLogitsCPUKernelFp16>)
}  // namespace mindspore::kernel
