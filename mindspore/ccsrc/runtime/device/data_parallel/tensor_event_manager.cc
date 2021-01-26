//
// Created by jojo on 1/26/21.
//

#include "runtime/device/data_parallel/tensor_event_manager.h"

#include "runtime/event.h"
#include "utils/log_adapter.h"

namespace mindspore::device {
TensorEventManager &TensorEventManager::GetInstance() {
  static TensorEventManager instance;
  return instance;
}

void TensorEventManager::Init(void *compute_stream, void *communication_stream) {
  compute_stream_ = compute_stream;
  communication_stream_ = communication_stream;
}

void *TensorEventManager::CreateEvent() {
  rtEvent_t event;
  auto ret = rtEventCreate(&event);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "rtEventCreate failed";
  }
  return event;
}
}  // namespace mindspore::device
