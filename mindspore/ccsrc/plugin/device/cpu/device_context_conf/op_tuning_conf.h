/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_DEVICE_CONTEXT_CONF_OP_TUNING_CONF_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_DEVICE_CONTEXT_CONF_OP_TUNING_CONF_H_

#include <memory>
#include <string>
#include <map>
#include "runtime/hardware/device_context_manager.h"
#include "include/backend/visible.h"

namespace mindspore {
namespace device {
namespace cpu {
const char kThreadsNumConf[] = "ThreadsNumConf";

void RegOpTuningConf(py::module *m);

class BACKEND_EXPORT CPUOpTuningConf {
 public:
  CPUOpTuningConf();
  ~CPUOpTuningConf();
  CPUOpTuningConf(const CPUOpTuningConf &) = delete;
  CPUOpTuningConf &operator=(const CPUOpTuningConf &) = delete;
  static std::shared_ptr<CPUOpTuningConf> GetInstance();

  void set_threads_num(uint32_t threads_num) {
    threads_num_ = threads_num;
    conf_status_[kThreadsNumConf] = true;
  }
  uint32_t threads_num() { return threads_num_; }
  bool IsThreadsNumConfigured() { return conf_status_.count(kThreadsNumConf); }

 private:
  static std::shared_ptr<CPUOpTuningConf> inst_context_;

  uint32_t threads_num_;

  std::map<std::string, bool> conf_status_;
};
}  // namespace cpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_DEVICE_CONTEXT_CONF_OP_TUNING_CONF_H_
