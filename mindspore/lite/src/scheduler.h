//
// Created by hgq on 2020/7/7.
//

#ifndef LITE_SCHEDULER_H
#define LITE_SCHEDULER_H

#include "src/lite_kernel.h"
#include "include/context.h"

namespace mindspore::lite {
class Scheduler {
 public:
  explicit Scheduler(const Context *ctx) : context(ctx) {};
  int Schedule(std::vector<kernel::LiteKernel *> *kernels);

 protected:
  // find schedule able kernels and save in markedKernelGroup
  int MarkKernels(const std::vector<kernel::LiteKernel *> &kernels);
  // construct SubGraphKernel for each kernel-group in markedKernelGroup
  kernel::SubGraphKernel *GetSubGraphKernels();
  // use SubGraphKernel to replace group in kernels
  int MergeKernels(std::vector<kernel::LiteKernel *> *kernels);

 protected:
  std::vector<std::vector<size_t>> markedKernelGroup;
  const Context *context = nullptr;
};
}

#endif  // LITE_SCHEDULER_H
