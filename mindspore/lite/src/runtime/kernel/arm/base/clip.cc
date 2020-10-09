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

#include "src/runtime/kernel/arm/base/clip.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/runtime/runtime_api.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Clip;

namespace mindspore::kernel {
int ClipCPUKernel::Init() { return RET_OK; }

int ClipCPUKernel::ReSize() { return RET_OK; }

int ClipCPUKernel::DoClip(int task_id) {
  auto input_addr = reinterpret_cast<float *>(in_tensors_.at(0)->MutableData());
  auto output_addr = reinterpret_cast<float *>(out_tensors_.at(0)->MutableData());
  auto length = in_tensors_.at(0)->ElementsNum();

  int stride = UP_DIV(length, thread_count_);
  int count = MSMIN(stride, length - stride * task_id);

  auto error_code = RET_OK;
  error_code = ClipFp32(input_addr + stride * task_id, count, output_addr + stride * task_id, min_val_, max_val_);
  if (error_code != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int ClipRun(void *cdata, int task_id) {
  auto activation_kernel = reinterpret_cast<ClipCPUKernel *>(cdata);
  auto error_code = activation_kernel->DoClip(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "ClipRun error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int ClipCPUKernel::Run() {
  auto ret = Prepare();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Prepare failed.";
    return ret;
  }
  if ((in_tensors_.size() != 3) || (out_tensors_.size() != 1)) {
    MS_LOG(ERROR) << "Unsupported clip structure.";
    return RET_ERROR;
  }
  min_val_ = *reinterpret_cast<float *>(in_tensors_.at(1)->MutableData());
  max_val_ = *reinterpret_cast<float *>(in_tensors_.at(2)->MutableData());
  int error_code = ParallelLaunch(this->context_->thread_pool_, ClipRun, this, thread_count_);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Activation function error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

kernel::LiteKernel *CpuClipFp32KernelCreator(const std::vector<lite::Tensor *> &inputs,
                                             const std::vector<lite::Tensor *> &outputs, OpParameter *opParameter,
                                             const lite::InnerContext *ctx, const kernel::KernelKey &desc,
                                             const mindspore::lite::PrimitiveC *primitive) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Clip);
  auto *kernel = new (std::nothrow) ClipCPUKernel(opParameter, inputs, outputs, ctx, primitive);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Clip, CpuClipFp32KernelCreator)
}  // namespace mindspore::kernel
