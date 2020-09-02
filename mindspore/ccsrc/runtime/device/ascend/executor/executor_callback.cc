//
// Created by jojo on 2020/8/8.
//

#include "executor_callback.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {
namespace ascend {
void ExecutorCallback::RegistCallback(const std::function<bool()>& callback) {
  std::lock_guard<std::mutex> guard(lock_);
  callback_queue_.push(callback);
}

void ExecutorCallback::Consume() {
  MS_LOG(INFO) << "Start Consume callback function";
  std::lock_guard<std::mutex> guard(lock_);
  MS_LOG(INFO) << "Get callback lock";
  while (!callback_queue_.empty()) {
    auto callback_func = callback_queue_.front();
    callback_queue_.pop();
    if (!callback_func) {
      MS_LOG(EXCEPTION) << "callback_func is empty";
    }
    auto ret = callback_func();
    if (!ret) {
      MS_LOG(ERROR) << "Execute Callback Failed";
      return;
    }
  }
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
