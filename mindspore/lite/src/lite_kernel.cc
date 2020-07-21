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

#include "src/lite_kernel.h"
#include "mindspore/lite/common/utils.h"

namespace mindspore::kernel {
void LiteKernel::InitOutTensorRefCount() {
  for (auto *tensor : this->outputs_) {
    tensor->SetRefCount(this->out_kernel_.size());
  }
}

int LiteKernel::DecOutTensorRefCount(lite::Allocator *allocator) {
  // todo hangangqiang
//  for (auto *tensor : this->outputs_) {
//    tensor->decRefCount();
//    if (0 >= tensor->RefCount()) {
//      auto ret = tensor->FreeData(allocator);
//      if (0 != ret) {
//        MS_LOG(ERROR) << "Free tensor data failed";
//        return ret;
//      }
//    }
//  }
  return 0;
}

void LiteKernelUtil::TopologicalSortKernels(std::vector<kernel::LiteKernel *> &kernels) {
  for (auto *kernel : kernels) {
    for (auto *search_kernel : kernels) {
      if (search_kernel == kernel) {
        continue;
      }
      for (auto *tensor : kernel->GetInputs()) {
        if (lite::IsContain(search_kernel->GetOutputs(), tensor)) {
          kernel->AddInKernel(search_kernel);
        }
      }
      for (auto *tensor : kernel->GetOutputs()) {
        if (lite::IsContain(search_kernel->GetInputs(), tensor)) {
          kernel->AddOutKernel(search_kernel);
        }
      }
    }
  }
}

void LiteKernelUtil::InitTensorRefCount(std::vector<kernel::LiteKernel *> &kernels) {
  for (auto *kernel : kernels) {
    kernel->InitOutTensorRefCount();
  }
}

int LiteKernelUtil::SetInput(LiteKernel &kernelMod, std::vector<tensor::Tensor *> inputs) { return -1; }
}  // namespace mindspore::kernel
