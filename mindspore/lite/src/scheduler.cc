//
// Created by hgq on 2020/7/7.
//

#include "scheduler.h"
#include "include/errorcode.h"
#include "src/backend/opencl/subgraph_opencl_kernel.h"

namespace mindspore::lite {
int Scheduler::Schedule(std::vector<kernel::LiteKernel *> *kernels) {
  MS_EXCEPTION_IF_NULL(context);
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
  return RET_OK;
}

int Scheduler::MarkKernels(const std::vector<kernel::LiteKernel *> &kernels) { return 0; }

kernel::SubGraphKernel *Scheduler::GetSubGraphKernels() { return nullptr; }

int Scheduler::MergeKernels(std::vector<kernel::LiteKernel *> *kernels) { return 0; }
}  // namespace mindspore::lite
