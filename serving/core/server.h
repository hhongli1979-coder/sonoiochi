#ifndef MINDSPORE_SERVER_H
#define MINDSPORE_SERVER_H

#include <string>
#include <mutex>
#include "util/status.h"
#include "version_control/model.h"
#include "include/inference.h"
#include "mindspore/ccsrc/debug/info.h"
namespace mindspore {
namespace serving {
class Session {
 public:
  static Session &Instance();
  Status CreatDeviceSession(const std::string &device, uint32_t device_id);
  Status Predict(const std::vector<std::shared_ptr<tensor::MSTensor>> &inputs, MultiTensor *output);
  Status Warmup(const MindSporeModelPtr model);
  Status Clear();

 private:
  Session() = default;
  ~Session() = default;
  int sesseion_id_{0};
  std::shared_ptr<inference::Session> session_{nullptr};
  FuncGraphPtr last_graph_{nullptr};
  uint32_t graph_id_{0};
  std::mutex mutex_;
  std::string device_type_;
};

class Server {
 public:
  Server() = default;
  ~Server() = default;
  Status BuildAndStart();
};
}  // namespace serving
}  // namespace mindspore
#endif  // MINDSPORE_SERVER_H
