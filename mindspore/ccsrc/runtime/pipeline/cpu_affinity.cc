//
// Created by jojo on 25-4-11.
//
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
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
      MS_LOG(ERROR) << "Set cpu affinity failed, cpu_ids " << cpu_ids;
      return;
  }

  MS_LOG(ERROR) << "Set cpu affinity success, cpu_ids " << cpu_ids;
}
}  // namespace mindspore
