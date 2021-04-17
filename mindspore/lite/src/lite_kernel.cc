/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "src/lite_kernel.h"
#include <algorithm>
#include <set>
#include "src/tensor.h"
#include "src/common/utils.h"
#include "src/runtime/infer_manager.h"
#include "src/common/version_manager.h"
#include "src/runtime/kernel/arm/base/merge.h"

namespace mindspore::kernel {
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
static const std::vector<schema::PrimitiveType> isReadyOpList = {schema::PrimitiveType_Merge};
static const std::vector<schema::PrimitiveType> freeInWorkTensorOpList = {schema::PrimitiveType_Merge};

bool LiteKernel::IsReady(const std::vector<lite::Tensor *> &scope_tensors) {
  MS_ASSERT(kernel_ != nullptr);
  if (kernel_->type() == schema::PrimitiveType_Merge) {
    return static_cast<MergeCPUKernel *>(kernel_)->IsReady(scope_tensors);
  }
  auto &in_tensors = this->in_tensors();
  return std::all_of(in_tensors.begin(), in_tensors.end(), [&](lite::Tensor *in_tensor) {
    if (IsContain(scope_tensors, in_tensor)) {
      return in_tensor->IsReady();
    } else {
      return true;
    }
  });
}

void LiteKernel::InitOutTensorInitRefCount() {
  for (auto *tensor : this->out_tensors()) {
    size_t init_ref_count = 0;
    for (auto *post_kernel : this->out_kernels_) {
      auto &post_in_tensors = post_kernel->in_tensors();
      init_ref_count +=
        std::count_if(post_in_tensors.begin(), post_in_tensors.end(),
                      [&tensor](const lite::Tensor *post_kernel_in_tensor) { return post_kernel_in_tensor == tensor; });
    }
    tensor->set_init_ref_count(init_ref_count);
  }
}

int LiteKernel::FreeInWorkTensor() const {
  MS_ASSERT(kernel_ != nullptr);
  if (kernel_->type() == schema::PrimitiveType_Merge) {
    return static_cast<MergeCPUKernel *>(kernel_)->FreeInWorkTensor();
  }
  for (auto &in_tensor : this->in_tensors()) {
    MS_ASSERT(in_tensor != nullptr);
    if (in_tensor->root_tensor() == in_tensor) {
      continue;
    }
    in_tensor->DecRefCount();
  }
  return RET_OK;
}

LiteKernel::LiteKernel(OpParameter *parameter, std::vector<lite::Tensor *> in_tensors,
                       std::vector<lite::Tensor *> out_tensors, const lite::Context *ctx) {
  auto kernel = new (std::nothrow) InnerKernel(parameter, in_tensors, out_tensors, ctx);
  if (kernel != nullptr) {
    kernel->set_lite_kernel(this);
    this->kernel_ = kernel;
  } else {
    MS_LOG(ERROR) << "new InnerKernel failed";
  }
  this->in_kernels_.clear();
  this->out_kernels_.clear();
}

int LiteKernel::PreProcess() {
  MS_ASSERT(kernel_ != nullptr);
  if (desc_.vendor == kBuiltin) {
    if (static_cast<InnerKernel *>(kernel_)->PreProcess() != RET_OK) {
      MS_LOG(ERROR) << "lite kernel PreProcess failed";
      return RET_ERROR;
    }
  }

  for (auto *output : this->out_tensors()) {
    MS_ASSERT(output != nullptr);
    if (this->desc().data_type == kNumberTypeFloat16 && output->data_type() == kNumberTypeFloat32) {
      output->set_data_type(kNumberTypeFloat16);
    }
    if (output->ElementsNum() >= MAX_MALLOC_SIZE / static_cast<int>(sizeof(int64_t))) {
      MS_LOG(ERROR) << "The size of output tensor is too big";
      return RET_ERROR;
    }
    auto ret = output->MallocData();
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "MallocData failed";
      return ret;
    }
  }
  return RET_OK;
}

int LiteKernel::PostProcess() {
  MS_ASSERT(kernel_ != nullptr);
  if (desc_.vendor == kBuiltin) {
    if (static_cast<InnerKernel *>(kernel_)->PostProcess() != RET_OK) {
      MS_LOG(ERROR) << "lite kernel PostProcess failed";
      return RET_ERROR;
    }
  }
  if (kernel_->type() != schema::PrimitiveType_Switch) {
    for (auto *output : this->out_tensors()) {
      MS_ASSERT(output != nullptr);
      output->ResetRefCount();
    }
  }
  return FreeInWorkTensor();
}

int LiteKernel::Run(const KernelCallBack &before, const KernelCallBack &after) {
  if (before != nullptr) {
    if (!before(TensorVectorCast(this->in_tensors()), TensorVectorCast(this->out_tensors()),
                {this->name(), this->type_str()})) {
      MS_LOG(WARNING) << "run kernel before_callback failed, name: " << this->name();
    }
  }
  // Support ZeroShape
  size_t zero_shape_num = 0;
  for (auto tensor : this->out_tensors()) {
    for (size_t i = 0; i < tensor->shape().size(); i++) {
      if (tensor->shape()[i] == 0) {
        zero_shape_num++;
        break;
      }
    }
  }
  if (zero_shape_num != this->out_tensors().size()) {
    auto ret = Run();
    if (RET_OK != ret) {
      MS_LOG(ERROR) << "run kernel failed, name: " << this->name();
      return ret;
    }
  }
  if (after != nullptr) {
    if (!after(TensorVectorCast(this->in_tensors()), TensorVectorCast(this->out_tensors()),
               {this->name(), this->type_str()})) {
      MS_LOG(WARNING) << "run kernel after_callback failed, name: " << this->name();
    }
  }
  return RET_OK;
}

std::string LiteKernel::ToString() const {
  std::ostringstream oss;
  oss << "LiteKernel: " << this->name();
  oss << ", Type: " << this->type_str();
  oss << ", " << this->in_tensors().size() << " InputTensors:";
  for (auto tensor : in_tensors()) {
    oss << " " << tensor;
  }
  oss << ", " << this->out_tensors().size() << " OutputTensors:";
  for (auto tensor : out_tensors()) {
    oss << " " << tensor;
  }
  oss << ", " << this->in_kernels_.size() << " InputKernels:";
  for (auto in_kernel : in_kernels_) {
    oss << " " << in_kernel->name();
  }
  oss << ", " << this->out_kernels_.size() << " OutputKernels:";
  for (auto out_kernel : out_kernels_) {
    oss << " " << out_kernel->name();
  }
  return oss.str();
}

void LiteKernel::FindInoutKernels(const std::vector<kernel::LiteKernel *> &scope_kernels) {
  // clean io kernels
  this->in_kernels_.clear();
  this->out_kernels_.clear();
  // find io kernels, need optimize time
  for (auto *tensor : this->in_tensors()) {
    for (auto *scope_kernel : scope_kernels) {
      if (scope_kernel == this) {
        continue;
      }
      if (lite::IsContain(scope_kernel->out_tensors(), tensor) && !lite::IsContain(this->in_kernels(), scope_kernel)) {
        this->AddInKernel(scope_kernel);
      }
    }
  }

  for (auto *tensor : this->out_tensors()) {
    for (auto *scope_kernel : scope_kernels) {
      if (scope_kernel == this) {
        continue;
      }
      if (lite::IsContain(scope_kernel->in_tensors(), tensor) && !lite::IsContain(this->out_kernels(), scope_kernel)) {
        this->AddOutKernel(scope_kernel);
      }
    }
  }
}
}  // namespace mindspore::kernel
