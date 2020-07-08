//
// Created by hgq on 2020/7/7.
//

#include "scheduler.h"

namespace mindspore::lite {
int Scheduler::Schedule(std::vector<kernel::LiteKernel *> *kernels) { return 0; }

int Scheduler::MarkKernels(const std::vector<kernel::LiteKernel *> &kernels) { return 0; }

kernel::SubGraphKernel *Scheduler::GetSubGraphKernels() { return nullptr; }

int Scheduler::MergeKernels(std::vector<kernel::LiteKernel *> *kernels) { return 0; }
}
