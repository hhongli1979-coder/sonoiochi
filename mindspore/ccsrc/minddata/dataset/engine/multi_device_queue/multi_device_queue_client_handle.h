/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_CLIENT_HANDLE_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_CLIENT_HANDLE_H_

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__ANDROID__) && !defined(ANDROID) && !defined(__APPLE__)
#include <sys/msg.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "minddata/dataset/core/config_manager.h"

#include "minddata/dataset/util/cond_var.h"
#include "minddata/dataset/util/lock.h"
#include "minddata/dataset/util/queue_map.h"
#include "minddata/dataset/util/task_manager.h"
#include "minddata/dataset/util/wait_post.h"

#include "minddata/dataset/util/random.h"
#include "minddata/dataset/util/services.h"
#include "minddata/dataset/util/sig_handler.h"

namespace mindspore {
namespace dataset {
class MDQClientHandle {
 public:
  MDQClientHandle(int32_t device_id, std::string queue_name, std::string host, int32_t port, bool send_epoch_end)
      : device_id_(device_id),
        queue_name_(std::move(queue_name)),
        host_(host),
        port_(port),
        send_epoch_end_(send_epoch_end) {}
  void exit();
  Status Start();
  static Status prepare_clients();
  static constexpr char kBinary[] = "mdq_client";

 private:
  static Status find_client_bin(std::string *path);

  int32_t device_id_;
  std::string queue_name_;
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__ANDROID__) && !defined(ANDROID) && !defined(__APPLE__)
  pid_t pid_;
#endif
  std::string host_;
  int32_t port_;
  bool send_epoch_end_;
};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_CLIENT_HANDLE_H_
