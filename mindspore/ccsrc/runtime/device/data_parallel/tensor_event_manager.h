//
// Created by jojo on 1/26/21.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_TENSOR_EVENT_MANAGER_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_TENSOR_EVENT_MANAGER_H_

#include <map>
#include <string>
#include <memory>

namespace mindspore::device {
struct DeviceEvent {
  void *event = nullptr;
  bool waited = false;
};

class TensorEventManager {
 public:
  TensorEventManager(const TensorEventManager &) = delete;
  TensorEventManager &operator=(const TensorEventManager &) = delete;

  static TensorEventManager &GetInstance();
  void Init(void *compute_stream, void *communication_stream);
  void *CreateEvent();
  void SaveTensorToEventMsg(const std::string &tensor_id, const std::shared_ptr<DeviceEvent> &event);
  void WaitEventOfTensor(const std::string &tensor_id);
  void *compute_stream() { return compute_stream_; }
  void *communication_stream() { return communication_stream_; }

 private:
  TensorEventManager() = default;
  ~TensorEventManager() = default;

  // key: tensor id, value: event
  std::map<std::string, std::shared_ptr<DeviceEvent>> tensor_to_event_;

  void *compute_stream_{nullptr};
  void *communication_stream_{nullptr};
};
}  // namespace mindspore::device
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_TENSOR_EVENT_MANAGER_H_
