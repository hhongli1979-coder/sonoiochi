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

#include "src/scheduler.h"
#include "include/errorcode.h"
#include "src/backend/opencl/subgraph_opencl_kernel.h"

namespace mindspore::lite {
int Scheduler::Schedule(const lite::Model *model, std::vector<kernel::LiteKernel *> *kernels) {
  MS_EXCEPTION_IF_NULL(context);
#if SUPPORT_GPU
  if (context->deviceCtx.type == DT_GPU) {
    std::vector<kernel::LiteKernel *> in_kernels;
    in_kernels.emplace_back(kernels->front());
    std::vector<kernel::LiteKernel *> out_kernels;
    out_kernels.emplace_back(kernels->back());
    auto subKernel = new kernel::SubGraphOpenCLKernel(kernels->front()->GetInputs(), kernels->back()->GetOutputs(),
                                                      in_kernels, out_kernels, *kernels);
    kernels->clear();
    kernels->emplace_back(subKernel);
  }
#endif
  return RET_OK;
}

int Scheduler::MarkKernels(const std::vector<kernel::LiteKernel *> &kernels) { return 0; }

kernel::SubGraphKernel *Scheduler::GetSubGraphKernels() { return nullptr; }

int Scheduler::MergeKernels(std::vector<kernel::LiteKernel *> *kernels) { return 0; }
}  // namespace mindspore::lite
