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

#include "mindspore/lite/src/executor.h"
#include "include/errorcode.h"

namespace mindspore::lite {
int Executor::Run(std::vector<tensor::MSTensor *> &inputs, std::vector<tensor::MSTensor *> &outputs,
                  std::vector<kernel::LiteKernel *> &kernels, Allocator *allocator,
                  const kernel::KernelCallBack &before, const kernel::KernelCallBack &after) {
  for (auto &inTensor : inputs) {
    if (inTensor == nullptr) {
      MS_LOG(ERROR) << "Graph input tensor is nullptr";
      return RET_ERROR;
    }
    // todo hangangqiang check input tensor format
  }
  kernel::LiteKernelUtil::InitTensorRefCount(kernels);
  for (auto *kernel : kernels) {
    MS_ASSERT(nullptr != kernel);
    auto &outputs = kernel->GetOutputs();
    for (auto *output : outputs) {
      MS_ASSERT(nullptr != output);
      output->MallocData(allocator);
    }
    kernel::CallBackParam callbackParam;
    callbackParam.name_callback_aram = kernel->Name();

    if (before != nullptr) {
      if (!before(kernel->GetInputs(), kernel->GetOutputs(), callbackParam)) {
        MS_LOG(ERROR) << "run kernel before_callback failed, name: " << kernel->Name();
      }
    }
    auto ret = kernel->Run();
    if (0 != ret) {
      MS_LOG(ERROR) << "run kernel failed, name: " << kernel->Name();
      return ret;
    }

    if (after != nullptr) {
      if (!after(kernel->GetInputs(), kernel->GetOutputs(), callbackParam)) {
        MS_LOG(ERROR) << "run kernel after_callback failed, name: " << kernel->Name();
      }
    }
    for (auto input_kernel : kernel->GetInKernels()) {
      MS_EXCEPTION_IF_NULL(input_kernel);
      ret = input_kernel->DecOutTensorRefCount(allocator);
      if (0 != ret) {
        MS_LOG(WARNING) << "DecOutTensorRefCount for kernel" << kernel->Name() << " failed";
      }
    }
  }
  // todo hangangqiang check output format
  return RET_OK;
}
}  // namespace mindspore::lite