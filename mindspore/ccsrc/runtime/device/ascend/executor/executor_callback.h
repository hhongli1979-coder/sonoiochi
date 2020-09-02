//
// Created by jojo on 2020/8/8.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_EXECUTOR_CALLBACK_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_EXECUTOR_CALLBACK_H_

#include <queue>
#include <mutex>
#include <functional>
#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace ascend {
class ExecutorCallback {
 public:
  static ExecutorCallback &GetInstance() {
    static ExecutorCallback instance;
    return instance;
  }

  void RegistCallback(const std::function<bool()>& callback);
  void Consume();

 private:
  ExecutorCallback() = default;
  ~ExecutorCallback() = default;
  DISABLE_COPY_AND_ASSIGN(ExecutorCallback);

  std::queue<std::function<bool()>> callback_queue_;
  std::mutex lock_;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_EXECUTOR_CALLBACK_H_
