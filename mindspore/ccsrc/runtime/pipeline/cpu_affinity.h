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
void set_cpu_affinity(const std::vector<int> &cpu_ids) {
  auto device_id = MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID);

  cpu_set_t mask;
  CPU_ZERO(&mask);
  for (auto cpu_id : cpu_ids) {
    uint32_t cpu_id_with_offset = 24 * device_id + cpu_id;
    CPU_SET(cpu_id_with_offset, &mask);
  }

  if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) != 0) {
    MS_LOG(ERROR) << "Set cpu affinity failed, cpu_ids offset " << cpu_ids << " device_id " << device_id;
    return;
  }

  MS_LOG(ERROR) << "Set cpu affinity success, cpu_ids offset " << cpu_ids << " device_id " << device_id;
}
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_CPU_AFFINITY_H_
