//
// Created by jojo on 1/26/21.
//

#include "runtime/device/data_parallel/tensor_event_manager.h"

#include "runtime/event.h"
#include "runtime/stream.h"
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

void TensorEventManager::SaveTensorToEventMsg(const std::string &tensor_id, const std::shared_ptr<DeviceEvent> &event) {
  tensor_to_event_[tensor_id] = event;
}

void TensorEventManager::WaitEventOfTensor(const std::string &tensor_id) {
  auto iter = tensor_to_event_.find(tensor_id);
  if (iter == tensor_to_event_.end()) {
    return;
  }
  MS_EXCEPTION_IF_NULL(iter->second);
  if (!iter->second->waited) {
    MS_LOG(INFO) << "device wait";
    void *event = iter->second->event;
    auto ret = rtStreamWaitEvent(compute_stream_, event);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "launch rtStreamWaitEvent failed, ret:" << ret;
    }
    iter->second->waited = true;
  }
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
