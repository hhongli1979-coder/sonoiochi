//
// Created by jojo on 25-4-11.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_CPU_AFFINITY_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_CPU_AFFINITY_H_
#include <vector>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include "runtime/pipeline/visible.h"
namespace mindspore {
RUNTIME_PIPELINE_EXPORT void set_cpu_affinity(const std::vector<int> &cpu_ids);
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_CPU_AFFINITY_H_
